"""Export a distilled Kokoro voice to ONNX, run it on CPU and compare it with Kokoro."""
import html
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["ORT_DISABLE_TELEMETRY"] = "1"

import numpy as np
import onnxruntime as ort
import soundfile as sf

from corpus import (DEFAULT_SCREEN, LOCALES, OUT, SR, STUDENT, TRAINING, asset, encode,
                    english, load, manifest_path, pronunciation, rows, splits, voice_key)
from voices import onnx_name

ort.disable_telemetry_events()


class Speech:
    """Reusable one-thread ONNX session and phonemizer for a local voice."""
    def __init__(self, path, config, voice):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.voice = np.array([config["voices"].index(voice)], np.int64)
        self.vocab = config["vocab"]
        locale = config.get("languages", {}).get(voice, "en-us")
        self.variant = {locale: key for key, locale in LOCALES.items()}[locale]
        self.pipe = None

    def render(self, ids, speed=1.):
        """Synthesize padded Kokoro phoneme IDs as a mono 24 kHz float32 waveform."""
        if not 0.25 <= speed <= 4:
            raise ValueError("Speed must be between 0.25 and 4")
        inputs = dict(input_ids=np.asarray([ids], np.int64),
                      speed=np.array([speed], np.float32), voice=self.voice)
        y = self.session.run(["waveform"], inputs)[0][0]
        if not y.size or not np.isfinite(y).all() or not y.any():
            raise ValueError("Invalid student waveform")
        return y

    def load_phonemizer(self):
        if self.pipe is None:
            self.pipe = english(self.variant)

    def tokenize(self, text):
        self.load_phonemizer()
        return encode(text, self.pipe, self.vocab)["ids"]

    def __call__(self, text, speed=1.):
        return self.render(self.tokenize(text), speed)


def baseline():
    config = json.loads(Path(asset(STUDENT, "config.json")).read_text())
    model = Speech(asset(STUDENT, "onnx/paradee_int8.onnx"), config, "af_heart")
    OUT.mkdir(parents=True, exist_ok=True)
    sf.write(OUT / "af_heart.wav", model(splits()["screen"][0]), SR)


def export(voice, smoke=False):
    base = OUT / voice
    ck = base / ("smoke" if smoke else "checkpoints")
    variant = pronunciation(voice)
    for half in ("text_side", "decoder"):
        settings = load(ck / half / "best.pt")["settings"]
        if settings["voice"] != voice or settings.get("pronunciation", "us") != variant:
            raise ValueError(f"{half} checkpoint does not match {voice} ({variant})")
    dest = base / ("smoke" if smoke else "") / "onnx"
    (dest / "data").mkdir(parents=True, exist_ok=True)
    config = json.loads(Path(asset(STUDENT, "config.json")).read_text())
    config.update(voices=[voice], languages={voice: LOCALES[variant]})
    cfg = dest / "config.json"
    cfg.write_text(json.dumps(config, indent=2))
    # The upstream parity check reads this relative path. Substitute validation
    # examples here so exporting does not synthesize any test material.
    val = json.loads(manifest_path("val", variant).read_text())
    check = dest / "data/heldout_200.jsonl"
    check.write_text("".join(json.dumps({"phonemes": r["ps"]}) + "\n" for r in val[:4]))
    subprocess.run([sys.executable, TRAINING / "scripts/export_paradee_v1_2.py",
                    ck / "decoder/best.pt", "--text", ck / "text_side/best.pt",
                    "--voices", voice, "--config", cfg, "--out", dest], cwd=dest, check=True,
                   env={**os.environ, "ORT_DISABLE_TELEMETRY": "1"})
    # The vendored exporter names both graphs after its upstream package.
    # Store them per voice so each artifacts/<voice>/onnx folder is self-describing.
    for quantized in (False, True):
        produced = dest / f"paradee{'_int8' if quantized else ''}.onnx"
        target = dest / onnx_name(voice, quantized)
        if produced.exists():
            produced.replace(target)


def local(voice):
    """Open a previously distilled voice from artifacts/<voice>/onnx for CPU inference."""
    voice = voice_key(voice)
    dest = OUT / voice / "onnx"
    return Speech(dest / onnx_name(voice), json.loads((dest / "config.json").read_text()), voice)


def listening_page(split, voice=None, *, candidates=DEFAULT_SCREEN):
    screen = split == "screen"
    dest = OUT if screen else OUT / voice / f"compare-{split}"
    labels = candidates if screen else ("teacher", "student")
    guidance = ("Listen for clear words, natural phrasing and the accent you want to preserve. "
                "US and UK refer to the pronunciation dictionary used with the same speaker." if screen else
                "Compare the speaker, vowel sounds, consonants, stress and rhythm. "
                "Note changes in accent and any skipped or repeated words.")
    page = ["<!doctype html><meta charset=utf-8><title>English listening test</title>",
            "<style>body{font:17px system-ui;margin:3em}label{display:inline-grid;"
            "margin:8px}audio{width:250px}</style>", f"<h1>{split}</h1><p>{guidance}</p>"]
    for i, text in enumerate(splits()[split]):
        page.append(f"<h3>{i+1}. {html.escape(text)}</h3>")
        for label in labels:
            folder = f"{label}/screen" if screen else label
            title = f"{label} ({pronunciation(label).upper()})" if screen else label
            page.append(f'<label>{title}<audio controls preload="none" src="{folder}/{i:04d}.wav"></audio></label>')
    path = dest / f"{split}.html"
    path.write_text("\n".join(page))
    print(path)


def compare(voice, split):
    """Time warmed INT8 inference on precomputed IDs and save paired listening samples."""
    model = local(voice)
    if model.variant != pronunciation(voice):
        raise ValueError("Export and teacher targets use different pronunciations")
    dest = OUT / voice / f"compare-{split}"
    for label in ("teacher", "student"):
        (dest / label).mkdir(parents=True, exist_ok=True)
    elapsed = seconds = 0.
    for i, row in enumerate(rows(voice, split)):
        ids = row["ids"].tolist()
        if i == 0:
            model.render(ids)
        start = time.perf_counter()
        audio = model.render(ids)
        elapsed += time.perf_counter() - start
        seconds += len(audio) / SR
        sf.write(dest / f"student/{i:04d}.wav", audio, SR)
        sf.write(dest / f"teacher/{i:04d}.wav", row["audio"].numpy(), SR)
    listening_page(split, voice)
    size = (OUT / voice / "onnx" / onnx_name(voice)).stat().st_size
    result = dict(voice=voice, split=split, onnx_bytes=size, threads=1,
                  graph_x_realtime=seconds / elapsed, audio_seconds=seconds,
                  size_ok=size < 15_000_000, graph_speed_ok=seconds >= 20 * elapsed)
    (dest / "benchmark.json").write_text(json.dumps(result, indent=2))
    print(result)
