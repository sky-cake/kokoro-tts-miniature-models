"""Capture Kokoro v1.0 speech and aligned training targets for voice distillation."""
import hashlib
import json
import os
import random
from pathlib import Path

# All project entry points import this module before third-party libraries.
# Force the opt-out even when a parent process set the variable to zero.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from kokoro import KModel, KPipeline

ROOT = Path(__file__).resolve().parent
TRAINING = ROOT / "vendor/paradee/training"
OUT = ROOT / "artifacts"
# The pack identifies the speaker. Its source language never switches the
# corpus or the phonemizer to another language.
VOICE_GROUPS = {
    "American English": (
        "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore",
        "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky", "am_adam",
        "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx",
        "am_puck", "am_santa",
    ),
    "British English": ("bf_alice", "bf_emma", "bf_isabella", "bf_lily",
                        "bm_daniel", "bm_fable", "bm_george", "bm_lewis"),
    "French": ("ff_siwis",),
    "Hindi": ("hf_alpha", "hf_beta", "hm_omega", "hm_psi"),
    "Italian": ("if_sara", "im_nicola"),
    "Japanese": ("jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro", "jm_kumo"),
    "Mandarin": ("zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zf_xiaoyi",
                 "zm_yunjian", "zm_yunxi", "zm_yunxia", "zm_yunyang"),
    "Brazilian Portuguese": ("pf_dora", "pm_alex", "pm_santa"),
    "Spanish": ("ef_dora", "em_alex", "em_santa"),
}
VOICES = tuple(v for group in VOICE_GROUPS.values() for v in group)
# Preserve the original no-argument screening run without generating 2,700 WAVs.
DEFAULT_SCREEN = VOICE_GROUPS["Mandarin"]
TEACHER = "hexgrad/Kokoro-82M"
TEACHER_REV = "f3ff3571791e39611d31c381e3a41a3af07b4987"
STUDENT = "sahilmahendrakar/Paradee-8M-v1.3"
STUDENT_REV = "b569f5efb789af5ba643a44af348427242ceb784"
SR = 24000
PHONEMIZERS = {"us": "a", "uk": "b"}
LOCALES = {"us": "en-us", "uk": "en-gb"}


def pronunciation(voice):
    """Resolve an optional -us/-uk variant, keeping the speaker ID separate."""
    pack, sep, variant = voice.partition("-")
    if pack not in VOICES or (sep and variant not in PHONEMIZERS):
        raise ValueError(f"Invalid voice {voice!r}. Use a Kokoro ID with an optional -us or -uk.")
    return variant or ("uk" if pack.startswith("b") else "us")


def voice_key(voice):
    # Keep existing names and avoid generating duplicate data for explicit defaults.
    variant = pronunciation(voice)
    pack = voice.partition("-")[0]
    return pack if variant == pronunciation(pack) else voice


def exported_voices():
    keys = dict.fromkeys(voice_key(f"{v}-{p}") for v in VOICES for p in PHONEMIZERS)
    return [v for v in keys if all((OUT / v / "onnx" / name).is_file()
                                   for name in ("config.json", "paradee_int8.onnx"))]


def splits():
    data = TRAINING / "data"
    texts = json.loads((data / "wikitext_sents.json").read_text())
    test = [json.loads(row)["text"] for row in (data / "heldout_200.jsonl").read_text().splitlines()]
    screen = (ROOT / "screen.txt").read_text().splitlines()
    key = lambda s: " ".join(s.casefold().split())
    seen = set(map(key, screen + test))
    if len(screen) != 50 or len(test) != 200 or len(seen) != 250 or test != texts[:200]:
        raise ValueError("Unexpected screening or held-out corpus")
    pool = []
    for text in texts[200:]:
        if key(text) not in seen and 40 <= len(text) <= 190:
            seen.add(key(text))
            pool.append(text)
    dev_train = random.Random(4060).sample(pool, 1400)
    return dict(screen=screen, test=test, val=dev_train[:400], train=dev_train[400:])


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def asset(repo, filename):
    revision = {TEACHER: TEACHER_REV, STUDENT: STUDENT_REV}[repo]
    return hf_hub_download(repo, filename, revision=revision)


def english(variant="us"):
    return KPipeline(lang_code=PHONEMIZERS[variant], model=False, repo_id=TEACHER)


def encode(text, pipe, vocab):
    ps, _ = pipe.g2p(text)
    ids = [vocab[c] for c in ps if c in vocab]
    if not ids or len(ps) > 510:
        raise ValueError(f"Outside Kokoro context: {text!r}")
    return dict(text=text, ps=ps, ids=[0, *ids, 0])


def manifest_path(split, variant):
    # Existing unsuffixed manifests were all made with the US dictionary.
    return OUT / (f"{split}.json" if variant == "us" else f"{split}-uk.json")


def manifest(pipe, vocab, split, variant):
    records = [encode(t, pipe, vocab) for t in splits()[split]]
    path = manifest_path(split, variant)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and json.loads(path.read_text()) != records:
        raise ValueError(f"Inputs changed: move artifacts/ before rebuilding {split}")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(records, ensure_ascii=False, indent=1))
    tmp.replace(path)
    return records


class Teacher:
    """Reuse one frozen Kokoro model across voice packs and capture aligned targets."""
    def __init__(self, device):
        self.pipes = {}
        self.model = KModel(repo_id=TEACHER, config=asset(TEACHER, "config.json"),
                            model=asset(TEACHER, "kokoro-v1_0.pth")).eval().to(device)
        self.cache = {}
        # Read the exact values from Kokoro's inference pass, including decoder inputs.
        def capture(name):
            def hook(module, args, value):
                self.cache[name] = value[0]
            return hook

        def prosody(module, args):
            self.cache.update(F0=args[1][0], N=args[2][0])

        p = self.model.predictor
        p.duration_proj.register_forward_hook(capture("logits"))
        p.text_encoder.register_forward_hook(capture("d"))
        self.model.text_encoder.register_forward_hook(capture("t_en"))
        self.model.decoder.register_forward_pre_hook(prosody)

    def select(self, voice):
        variant = pronunciation(voice)
        if variant not in self.pipes:
            self.pipes[variant] = english(variant)
        pipe = self.pipes[variant]
        pack = voice.partition("-")[0]
        self.pack = pipe.load_voice(asset(TEACHER, f"voices/{pack}.pt"))
        return pipe

    def render(self, record, seed):
        torch.manual_seed(seed)
        self.cache.clear()
        style = self.pack[len(record["ps"]) - 1]
        result = self.model(record["ps"], style, return_output=True)
        cache = self.cache
        row = dict(record, ids=torch.tensor(record["ids"]), pred_dur=result.pred_dur,
                   dur=cache["logits"].sigmoid().sum(-1).cpu(),
                   audio=(result.audio.clamp(-1, 1) * 32767).short())
        for name in ("d", "t_en", "F0", "N"):
            x = cache[name].cpu()
            row[name] = x.half() if name in ("d", "t_en") else x
        frames = int(row["pred_dur"].sum())
        if (len(row["audio"]) != frames * 600 or len(row["F0"]) != 2 * frames
                or row["N"].shape != row["F0"].shape
                or row["t_en"].shape != (512, len(row["ids"]))
                or not torch.isfinite(result.audio).all() or not row["audio"].any()
                or not all(torch.isfinite(row[k]).all() for k in ("d", "t_en", "dur", "F0", "N"))):
            raise ValueError(f"Invalid teacher output: {record['text']}")
        return row


def save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def generate(teacher, voice, split, smoke=False):
    variant = pronunciation(voice)
    pipe = teacher.select(voice)
    records = manifest(pipe, teacher.model.vocab, split, variant)
    if smoke:
        records = records[:2]
    dest = OUT / voice / ("smoke" if smoke else "") / split
    dest.mkdir(parents=True, exist_ok=True)
    # Legacy data had no marker and always used US pronunciation.
    marker = dest / "pronunciation.txt"
    if marker.exists():
        previous = marker.read_text().strip()
    else:
        previous = "us" if any(dest.glob("*.pt")) or any(dest.glob("*.wav")) else variant
    if previous != variant:
        raise ValueError(f"{dest} contains {previous} targets. Move it before generating {variant} targets.")
    marker.write_text(variant)
    print(f"{voice}: {LOCALES[variant]} / {split}", flush=True)
    for i, record in enumerate(records):
        path = dest / f"{i:04d}.pt"
        wav = path.with_suffix(".wav")
        if path.exists() or (split == "screen" and wav.exists()):
            continue
        row = teacher.render(record, i)
        if split == "screen":
            tmp = wav.with_suffix(".tmp.wav")
            sf.write(tmp, row["audio"].numpy(), SR)
            tmp.replace(wav)
        else:
            save(row, path)
        if (i + 1) % 25 == 0 or i + 1 == len(records):
            print(f"{voice} {split}: {i+1}/{len(records)}", flush=True)


def rows(voice, split, limit=None, smoke=False):
    records = json.loads(manifest_path(split, pronunciation(voice)).read_text())
    if [r["text"] for r in records] != splits()[split]:
        raise ValueError("Split manifest changed")
    for i, record in enumerate(records[:limit]):
        row = load(OUT / voice / ("smoke" if smoke else "") / split / f"{i:04d}.pt")
        if row["ps"] != record["ps"] or row["ids"].tolist() != record["ids"]:
            raise ValueError(f"Stale targets in {split} row {i}")
        yield row
