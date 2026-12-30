"""Read text aloud on CPU with a compact INT8 model distilled from a Kokoro voice."""
import argparse
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

os.environ["ORT_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

from voices import OUT, SR, exported_voices, onnx_name, voice_key


def synthesize(texts, voice, speed, timings):
    """Load the voice once and join independent utterances with 150 ms of silence."""
    import numpy as np
    import synthesis

    start = perf_counter()
    model = synthesis.local(voice)
    loaded = perf_counter()
    model.load_phonemizer()
    ready = perf_counter()
    if timings:
        print(f"Model load: {(loaded - start) * 1000:.2f} ms", file=sys.stderr)
        print(f"Phonemizer load: {(ready - loaded) * 1000:.2f} ms", file=sys.stderr)

    clips = []
    total = inference = 0.0
    for i, text in enumerate(texts, 1):
        start = perf_counter()
        try:
            ids = model.tokenize(text)
            encoded = perf_counter()
            clip = model.render(ids, speed)
        except ValueError as exc:
            raise ValueError(f"Text {i}: {exc}") from exc
        end = perf_counter()
        total += end - start
        inference += end - encoded
        if timings:
            print(f"[{i}/{len(texts)}] Text to audio: {(end - start) * 1000:.2f} ms "
                  f"(phonemization: {(encoded - start) * 1000:.2f} ms, "
                  f"inference: {(end - encoded) * 1000:.2f} ms)", file=sys.stderr)
        if clips:
            clips.append(np.zeros(SR * 150 // 1000, dtype=np.float32))
        clips.append(clip)
    if timings and len(texts) > 1:
        print(f"Total text to audio: {total * 1000:.2f} ms "
              f"(inference: {inference * 1000:.2f} ms)", file=sys.stderr)
    return np.concatenate(clips) if len(clips) > 1 else clips[0]


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m tts", description=__doc__,
        epilog="To distill another voice, run bash run-pilot.sh VOICE. "
               "List Kokoro source IDs with python pilot.py voices.")
    parser.add_argument("text", nargs="*", help="Strings in order (default: stdin). Use single quotes for !! in Bash.")
    parser.add_argument("-t", "--timings", "--timing", action="store_true",
                        help="Show load times and per-string inference times on stderr")
    parser.add_argument("-v", "--voice", default="zf_xiaoyi", metavar="VOICE",
                        help="Local INT8 voice or trained variant, e.g. jf_alpha-uk (default: zf_xiaoyi)")
    parser.add_argument("--list-voices", action="store_true",
                        help="List locally exported voices and exit")
    parser.add_argument("-s", "--speed", type=float, default=1.0,
                        help="Speed multiplier, 0.25 to 4 (default: 1)")
    parser.add_argument("-p", "--play", action="store_true",
                        help="Play through the speakers using ffplay")
    parser.add_argument("-o", "--output", type=Path, metavar="FILE.wav",
                        help="Save a WAV (default: speech.wav unless --play is used)")
    args = parser.parse_intermixed_args(argv)
    if args.list_voices:
        print("\n".join(exported_voices()) or "No local exports. Run bash run-pilot.sh VOICE.")
        return
    try:
        args.voice = voice_key(args.voice)
    except ValueError as exc:
        parser.error(f"{exc} Use --list-voices for local exports.")
    if not 0.25 <= args.speed <= 4:
        parser.error("--speed must be between 0.25 and 4")
    if not args.text:
        if sys.stdin.isatty():
            parser.error("Provide text in quotes or pipe it to stdin")
        args.text = [sys.stdin.read()]
    texts = [" ".join(text.split()) for text in args.text]
    if not all(texts):
        parser.error("Text cannot be empty")
    if not args.play and args.output is None:
        args.output = Path("speech.wav")
    if args.output and args.output.suffix.lower() != ".wav":
        parser.error("--output must be a .wav file")
    folder = OUT / args.voice / "onnx"
    if not all((folder / name).is_file() for name in ("config.json", onnx_name(args.voice))):
        parser.error(f"No exported model for {args.voice} in {folder}")

    try:
        import soundfile as sf

        audio = synthesize(texts, args.voice, args.speed, args.timings)
        buffer = io.BytesIO()
        sf.write(buffer, audio, SR, format="WAV", subtype="PCM_16")
        wav = buffer.getvalue()
        if args.output:
            args.output.write_bytes(wav)
            print(f"Saved {args.output} ({len(audio) / SR:.2f} s)", file=sys.stderr)
        if args.play:
            player = shutil.which("ffplay")
            if not player:
                parser.exit(1, "Playback requires ffplay. Install the Debian ffmpeg package.\n")
            subprocess.run([player, "-nodisp", "-autoexit", "-loglevel", "error", "-i", "pipe:0"],
                           input=wav, check=True)
    except subprocess.CalledProcessError:
        parser.exit(1, "Playback failed. See the ffplay error above.\n")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"tts: {exc}\n")


if __name__ == "__main__":
    main()
