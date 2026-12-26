import io
import json
import random
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from corpus import DEFAULT_SCREEN, VOICES, Teacher, encode, manifest_path, pronunciation, splits, voice_key
from pilot import main
from scoring import report
from synthesis import Speech
from train import DecoderLoss, TextStudent, VDecoder, crop, initial_style, text_loss

import torch


class Inputs(unittest.TestCase):
    def test_splits(self):
        data = splits()
        self.assertEqual({k: len(v) for k, v in data.items()},
                         dict(train=1000, val=400, test=200, screen=50))
        self.assertEqual(len({s.casefold() for v in data.values() for s in v}), 1650)
        self.assertEqual(data, splits())

    def test_catalog_and_styles(self):
        self.assertEqual(len(set(VOICES)), 54)
        self.assertEqual(len(DEFAULT_SCREEN), 8)
        for name in ("af_bella", "jf_alpha", "zf_xiaoyi", "ff_siwis"):
            self.assertIn(name, VOICES)
            self.assertEqual(initial_style(name), "af_heart")
        for name in ("am_puck", "em_alex", "hm_psi", "im_nicola", "pm_santa"):
            self.assertIn(name, VOICES)
            self.assertEqual(initial_style(name), "am_puck")
        self.assertEqual(initial_style("bf_emma"), "bf_isabella")
        self.assertEqual(initial_style("bm_george"), "bm_fable")
        self.assertEqual(initial_style("bf_emma-us"), "af_heart")
        self.assertEqual(initial_style("jm_kumo-uk"), "bm_fable")

    def test_pronunciation_variants(self):
        for name in VOICES:
            us, uk = (voice_key(f"{name}-{suffix}") for suffix in ("us", "uk"))
            self.assertNotEqual(us, uk)
            self.assertEqual(pronunciation(us), "us")
            self.assertEqual(pronunciation(uk), "uk")
            self.assertEqual(name, uk if name.startswith("b") else us)
        self.assertEqual(manifest_path("train", "us").name, "train.json")
        self.assertNotEqual(manifest_path("train", "us"), manifest_path("train", "uk"))
        for invalid in ("jf_alpha-ja", "af_bella-", "bm_fable-uk-us", "../bad"):
            with self.assertRaises(ValueError):
                voice_key(invalid)

    def test_teacher_uses_same_pack_for_both_pronunciations(self):
        teacher = Teacher.__new__(Teacher)
        teacher.pipes = {}
        with patch("corpus.asset", side_effect=lambda repo, path: path), \
             patch("corpus.english") as pipe:
            teacher.select("jf_alpha")
            teacher.select("jf_alpha-uk")
            self.assertEqual([c.args[0] for c in pipe.call_args_list], ["us", "uk"])
            self.assertEqual([c.args[0] for c in pipe.return_value.load_voice.call_args_list],
                             ["voices/jf_alpha.pt"] * 2)

    def test_inference_uses_exported_pronunciation(self):
        with patch("onnxruntime.InferenceSession"), patch("synthesis.english") as english:
            for name, locale, expected in [("jf_alpha-uk", "en-gb", "uk"),
                                            ("zf_xiaoyi", "en-us", "us")]:
                config = dict(voices=[name], languages={name: locale}, vocab={})
                voice = Speech("model.onnx", config, name)
                voice.load_phonemizer()
                english.assert_called_with(expected)

    def test_select_voices(self):
        with patch("synthesis.export") as export:
            main(["export", "bf_emma"])
            export.assert_called_once_with("bf_emma")
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_name", return_value="test"), \
             patch("torch.cuda.mem_get_info", return_value=(0, 0)), \
             patch("scoring.rank") as rank, redirect_stdout(io.StringIO()):
            main(["rank", "jf_alpha", "af_bella"])
            rank.assert_called_once_with(("jf_alpha", "af_bella"))
            main(["rank", "jf_alpha-us", "jf_alpha", "jf_alpha-uk"])
            rank.assert_called_with(("jf_alpha", "jf_alpha-uk"))
            main(["rank"])
            rank.assert_called_with(DEFAULT_SCREEN)
        for argv in (["export", "../bad"], ["train", "af_bella", "am_puck"], ["train"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(argv)

    def test_tokenization(self):
        class Pipe:
            def g2p(self, text):
                return text, None

        vocab = {"a": 1, "b": 2}
        self.assertEqual(encode("a?b", Pipe(), vocab)["ids"], [0, 1, 2, 0])
        for text in ("", "?", "a" * 511):
            with self.assertRaises(ValueError):
                encode(text, Pipe(), vocab)


class Ranking(unittest.TestCase):
    def test_word_weighting_and_tiebreak(self):
        texts = ["Hello!", "We like green tea."]
        scores = {"first": {"wer": ["hello", "we like tea"], "utmos": [4., 4.]},
                  "second": {"wer": ["", "we like green tea"], "utmos": [4., 4.5]},
                  "third": {"wer": ["hello", "we like green tea"], "utmos": [3., 3.]}}
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            report(dest, texts, scores)
            rows = json.loads((dest / "summary.json").read_text())
            self.assertEqual([row["voice"] for row in rows], ["third", "second", "first"])
            self.assertAlmostEqual(rows[1]["wer_percent"], 20.)
            self.assertEqual(rows[1]["utmos"], 4.25)
            self.assertEqual(rows[1]["review"], [0])
            self.assertIn("../first/screen/0001.wav", (dest / "index.html").read_text())


class Training(unittest.TestCase):
    def test_crop_and_backprop(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for training checks")
        torch.set_num_threads(2)
        rng = random.Random(1)
        def example(n):
            return dict(ids=torch.arange(n), pred_dur=torch.ones(n, dtype=torch.long) * 2,
                        dur=torch.full((n,), 2.), t_en=torch.randn(512, n),
                        F0=torch.full((4*n,), 160.), N=torch.randn(4*n),
                        audio=torch.randint(-1000, 1000, (1200*n,), dtype=torch.int16))
        batch = [example(12), example(35)]
        features, f0, _, audio, phase = crop(batch[0], rng)
        self.assertEqual(features.shape, (512, 64))
        self.assertEqual(len(f0), 128)
        self.assertEqual(len(audio), 38400)
        self.assertFalse(audio[12*1200:].any())
        self.assertEqual(phase.item(), 0.)
        for model, fn in [(TextStudent("s+mlp"), text_loss),
                          (VDecoder(head="v2", dim=160, blocks=4), DecoderLoss("cuda"))]:
            loss = fn(model.cuda(), batch, "cuda", rng)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(torch.isfinite(model.style.grad).all())
            self.assertGreater(float(model.style.grad.norm()), 0.)


if __name__ == "__main__":
    unittest.main()
