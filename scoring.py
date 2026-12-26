"""Compare Kokoro voices and their distilled models using Whisper and UTMOS on CUDA."""
import hashlib
import html
import json
import math
import statistics
import sys

from corpus import DEFAULT_SCREEN, OUT, ROOT, SR, manifest_path, pronunciation, splits

import jiwer
import soundfile as sf
import torch
import torchaudio
import whisper
from whisper.normalizers import EnglishTextNormalizer

sys.path.insert(0, str(ROOT / "vendor/SpeechMOS"))
from vendor.SpeechMOS.hubconf import utmos22_strong


class Evaluator:
    def __init__(self, metric):
        if not torch.cuda.is_available():
            raise RuntimeError("Scoring requires CUDA")
        self.metric = metric
        self.resample = torchaudio.transforms.Resample(SR, 16000).cuda()
        if metric == "wer":
            self.normalize = EnglishTextNormalizer()
            self.model = whisper.load_model("base", device="cuda").eval()
        elif metric == "utmos":
            self.model = utmos22_strong().eval().cuda()
        else:
            raise ValueError(metric)

    @torch.no_grad()
    def run(self, folder, count):
        values = []
        for i in range(count):
            path = folder / f"{i:04d}.wav"
            audio, sr = sf.read(path, dtype="float32")
            if sr != SR or audio.ndim != 1 or not audio.size:
                raise ValueError(f"Expected mono {SR} Hz audio: {path}")
            x = self.resample(torch.from_numpy(audio).cuda())
            if self.metric == "wer":
                result = self.model.transcribe(x, language="en", fp16=True, temperature=0,
                                               condition_on_previous_text=False)
                values.append(self.normalize(result["text"]))
            else:
                value = self.model(x[None], 16000).item()
                if not math.isfinite(value):
                    raise ValueError(f"Invalid UTMOS: {path}")
                values.append(value)
        return values

    def aggregate(self, texts, values):
        if self.metric == "wer":
            return 100 * jiwer.wer([self.normalize(t) for t in texts], values)
        return statistics.mean(values)


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def score(voice, split, metric):
    dest = OUT / voice / f"compare-{split}"
    texts = splits()[split]
    evaluator = Evaluator(metric)
    scores = {}
    for label in ("teacher", "student"):
        values = evaluator.run(dest / label, len(texts))
        write_json(dest / f"{label}-{metric}.json", values)
        scores[label] = evaluator.aggregate(texts, values)
    delta = scores["student"] - scores["teacher"]
    scores.update(student_minus_teacher=delta, meets_target=delta <= 1 if metric == "wer" else delta >= -.15)
    write_json(dest / f"{metric}.json", scores)
    print(metric, scores)


def report(dest, texts, results):
    normalize = EnglishTextNormalizer()
    refs = [normalize(t) for t in texts]
    summary = []
    for voice, scores in results.items():
        transcriptions, mos = scores["wer"], scores["utmos"]
        if len(transcriptions) != len(texts) or len(mos) != len(texts):
            raise ValueError(f"Incomplete scores for {voice}")
        errors = [jiwer.wer(r, h) for r, h in zip(refs, transcriptions)]
        worst = sorted(range(len(errors)), key=errors.__getitem__, reverse=True)
        summary.append(dict(voice=voice, clips=len(texts), wer_percent=100 * jiwer.wer(refs, transcriptions),
                            utmos=statistics.mean(mos), review=[i for i in worst if errors[i]][:3]))
    summary.sort(key=lambda row: (row["wer_percent"], -row["utmos"]))
    write_json(dest / "summary.json", summary)
    page = ["<!doctype html><meta charset=utf-8><title>Kokoro voice screening</title>",
            "<style>body{font:17px system-ui;margin:3em;max-width:65em}td,th{padding:.5em}"
            "table{border-collapse:collapse}tr{border-bottom:1px solid #aaa}audio{display:block}</style>",
            "<h1>Kokoro voice screening</h1><p>Whisper base word error rate (lower is better), "
            "then mean UTMOS22-strong (higher is better). Listen for speaker identity and accent "
            "in the <a href='../screen.html'>full listening test</a>.</p>",
            "<table><tr><th>Voice<th>Clips<th>WER<th>UTMOS"]
    print(f"{'Voice':16} {'WER':>8} {'UTMOS':>8}")
    for row in summary:
        voice, wer, mos = row["voice"], row["wer_percent"], row["utmos"]
        print(f"{voice:16} {wer:7.2f}% {mos:8.3f}")
        page.append(f"<tr><td><a href='#{voice}'>{voice}</a><td>{len(texts)}<td>{wer:.2f}%<td>{mos:.3f}")
    page.append("</table><h2>Largest transcription differences</h2>"
                "<p>These can reflect recognition errors as well as pronunciation. Transcripts are normalized.</p>")
    for row in summary:
        voice = row["voice"]
        page.append(f"<h3 id='{voice}'>{voice}</h3>")
        if not row["review"]:
            page.append("<p>No word errors.</p>")
        for i in row["review"]:
            hyp = results[voice]["wer"][i]
            page.append(f"<p>{i+1}. {html.escape(texts[i])}<br>Whisper: {html.escape(hyp)}"
                        f"<audio controls preload='none' src='../{voice}/screen/{i:04d}.wav'></audio></p>")
    (dest / "index.html").write_text("\n".join(page))
    print(dest / "index.html")


def rank(voices=DEFAULT_SCREEN):
    texts = splits()["screen"]
    for variant in {pronunciation(v) for v in voices}:
        path = manifest_path("screen", variant)
        if not path.exists() or [r["text"] for r in json.loads(path.read_text())] != texts:
            raise ValueError(f"Run screen for the selected {variant} voices before ranking")
    dest = OUT / "ranking"
    dest.mkdir(exist_ok=True)
    results = {}
    for voice in voices:
        fingerprint = hashlib.sha256(f"whisper-base-{whisper.__version__}-utmos22-v1.2.0".encode())
        for i in range(len(texts)):
            fingerprint.update((OUT / voice / "screen" / f"{i:04d}.wav").read_bytes())
        path = dest / f"{voice}.json"
        cached = json.loads(path.read_text()) if path.exists() else {}
        results[voice] = cached if cached.get("sha256") == fingerprint.hexdigest() else {
            "sha256": fingerprint.hexdigest()}
    for metric in ("wer", "utmos"):
        evaluator = None
        for voice, scores in results.items():
            if metric in scores:
                continue
            print(f"{metric}: {voice} ({len(texts)} clips)", flush=True)
            evaluator = evaluator or Evaluator(metric)
            scores[metric] = evaluator.run(OUT / voice / "screen", len(texts))
            write_json(dest / f"{voice}.json", scores)
            print(f"{metric}: {evaluator.aggregate(texts, scores[metric]):.3f}", flush=True)
        del evaluator
    report(dest, texts, results)
