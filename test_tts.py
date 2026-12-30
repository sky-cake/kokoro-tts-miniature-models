import io
import tempfile
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from corpus import SR
from tts import main

import numpy as np


class SpeechCLI(unittest.TestCase):
    @patch("pathlib.Path.is_file", return_value=True)
    @patch("tts.subprocess.run")
    @patch("tts.shutil.which", return_value="/usr/bin/ffplay")
    @patch("synthesis.local")
    def test_multiple_strings(self, local, player, run, is_file):
        model = local.return_value
        model.render.side_effect = [np.full(100, .5), np.full(200, -.5)]
        err = io.StringIO()
        with redirect_stderr(err), patch("tts.perf_counter", side_effect=range(9)):
            main(["First text.", "-t", "Second text.", "--play"])
        local.assert_called_once_with("zf_xiaoyi")
        model.load_phonemizer.assert_called_once()
        self.assertEqual([c.args[0] for c in model.tokenize.call_args_list],
                         ["First text.", "Second text."])
        self.assertEqual(model.render.call_count, 2)
        self.assertIn("Model load: 1000.00 ms", err.getvalue())
        self.assertIn("[2/2] Text to audio: 2000.00 ms", err.getvalue())
        self.assertIn("Total text to audio: 4000.00 ms (inference: 2000.00 ms)", err.getvalue())
        run.assert_called_once()
        with wave.open(io.BytesIO(run.call_args.kwargs["input"])) as wav:
            self.assertEqual(wav.getframerate(), SR)
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        self.assertEqual(len(samples), 300 + SR * 150 // 1000)
        self.assertTrue((samples[:100] > 0).all())
        self.assertFalse(samples[100:-200].any())
        self.assertTrue((samples[-200:] < 0).all())

    def test_list_voices_uses_voice_specific_names(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "zf_xiaoyi" / "onnx"
            dest.mkdir(parents=True)
            (dest / "config.json").write_text("{}")
            (dest / "zf_xiaoyi_int8.onnx").write_bytes(b"")
            out = io.StringIO()
            with patch("voices.OUT", Path(folder)), redirect_stdout(out):
                main(["--list-voices"])
            self.assertEqual(out.getvalue().splitlines(), ["zf_xiaoyi"])

    def test_empty_string_rejected(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exit_info:
            main(["Hello", "  "])
        self.assertEqual(exit_info.exception.code, 2)

    @patch("pathlib.Path.is_file", return_value=True)
    @patch("tts.subprocess.run")
    @patch("tts.shutil.which", return_value="/usr/bin/ffplay")
    @patch("tts.synthesize", return_value=np.zeros(2400))
    def test_end_of_options_and_punctuation(self, synthesize, player, run, is_file):
        texts = ["Good morning!", "MALISIS DOORS!! I love that mod. x_x"]
        main(["--timings", "--voice", "zf_xiaoyi", "--play", "--", *texts])
        synthesize.assert_called_once_with(texts, "zf_xiaoyi", 1.0, True)
        run.assert_called_once()
