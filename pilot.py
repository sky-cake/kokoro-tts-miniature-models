"""Distill any Kokoro v1.0 voice into a compact ONNX model for fast CPU inference."""
import argparse
import json
import os

# Set before importing ML libraries. Paradee's exporter inherits this environment.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import soundfile as sf
import torch

import scoring
import synthesis
from corpus import (DEFAULT_SCREEN, OUT, STUDENT, VOICE_GROUPS, Teacher,
                    asset, exported_voices, generate, splits, voice_key)
from train import train

PHASES = {
    "voices": "List source voices and locally exported models (offline).",
    "check": "Check CUDA, available memory and corpus sizes.",
    "baseline": "Render a sample with the original Paradee af_heart model.",
    "screen": "Render 50 samples per candidate with Kokoro.",
    "rank": "Score screened candidates with Whisper and UTMOS.",
    "smoke": "Check one CUDA update per model half on a tiny sample.",
    "prepare": "Generate 1,000 training and 400 validation records, or 200 test records.",
    "train": "Fine-tune a separate text encoder and decoder for one voice.",
    "export": "Write FP32 and weight-only INT8 ONNX graphs for one voice.",
    "compare": "Benchmark the INT8 graph on CPU and save paired WAVs.",
    "wer": "Compare word error rates on the paired WAVs.",
    "utmos": "Compare predicted naturalness on the paired WAVs.",
    "say": "Save one utterance as artifacts/VOICE/speech.wav. See also python -m tts.",
}


def main(argv=None):
    phase_help = "\n".join(f"  {name:10} {help_text}" for name, help_text in PHASES.items())
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""Phases:
{phase_help}

Examples:
  python pilot.py voices
  python pilot.py screen af_bella bm_george jf_alpha
  python pilot.py rank af_bella bm_george jf_alpha
  python pilot.py screen jf_alpha-us jf_alpha-uk
  bash run-pilot.sh af_bella

British voices use UK pronunciation; others default to US. Append -us or -uk
to try either dictionary with any speaker. Both read the same English text.
Training and scoring require CUDA. Exported voices run on CPU.
Without voice IDs, screen and rank reuse the original eight-voice selection.""")
    parser.add_argument("phase", choices=PHASES, metavar="PHASE", help="One stage listed below")
    parser.add_argument("voices", nargs="*", metavar="VOICE",
                        help="Kokoro pack ID; screen and rank accept multiple IDs")
    parser.add_argument("--split", choices=["val", "test"], default="val",
                        help="Evaluation split for prepare, compare, wer and utmos (default: val)")
    parser.add_argument("--batch", type=int, default=8, help="Training batch size (default: 8)")
    parser.add_argument("--text-steps", type=int, default=1200, help="Text updates (default: 1200)")
    parser.add_argument("--decoder-steps", type=int, default=2400, help="Decoder updates (default: 2400)")
    parser.add_argument("--text", help="Text to read with say")
    args = parser.parse_args(argv)
    phase = args.phase
    try:
        args.voices = [voice_key(name) for name in args.voices]
    except ValueError as exc:
        parser.error(f"{exc} Run python pilot.py voices for IDs.")
    if phase in ("voices", "check", "baseline"):
        if args.voices:
            parser.error(f"{phase} takes no voice IDs")
    elif phase in ("screen", "rank"):
        candidates = tuple(dict.fromkeys(args.voices)) or DEFAULT_SCREEN
    elif len(args.voices) != 1:
        parser.error(f"{phase} requires exactly one Kokoro voice ID")
    else:
        voice = args.voices[0]
    if phase == "voices":
        print("Kokoro v1.0 source voices by original language")
        for language, names in VOICE_GROUPS.items():
            print(f"{language}: {', '.join(names)}")
        print("Local INT8 exports:", ", ".join(exported_voices()) or "none")
        return
    gpu_phase = phase in ("check", "screen", "rank", "smoke", "prepare", "train", "wer", "utmos")
    device = "cuda" if gpu_phase else "cpu"
    if min(args.batch, args.text_steps, args.decoder_steps) < 1 or args.batch > 1000:
        parser.error("Use positive step counts and batch size 1–1000")
    if phase == "say" and not args.text:
        parser.error("say requires --text")
    torch.set_num_threads(2)
    cuda = torch.cuda.is_available()
    if gpu_phase:
        print("torch", torch.__version__, "CUDA runtime", torch.version.cuda)
        if not cuda:
            parser.error(f"{phase} requires CUDA. Run on the GPU host and check the NVIDIA driver.")
        print(torch.cuda.get_device_name(), "free/total GiB",
              [round(n / 2**30, 1) for n in torch.cuda.mem_get_info()], flush=True)
    if phase == "check":
        print({s: len(t) for s, t in splits().items()})
        return
    if phase == "rank":
        scoring.rank(candidates)
        return
    if phase == "baseline":
        synthesis.baseline()
    if phase in ("screen", "prepare", "smoke"):
        teacher = Teacher(device)
        with open(asset(STUDENT, "config.json")) as f:
            if json.load(f)["vocab"] != teacher.model.vocab:
                raise ValueError("Teacher and student vocabularies differ")
        if phase == "screen":
            for name in candidates:
                generate(teacher, name, "screen")
            synthesis.listening_page("screen", candidates=candidates)
        else:
            for split in (["test"] if phase == "prepare" and args.split == "test" else ["train", "val"]):
                generate(teacher, voice, split, smoke=phase == "smoke")
        del teacher
    if phase in ("smoke", "train"):
        smoke = phase == "smoke"
        for half, steps in [("text_side", args.text_steps), ("decoder", args.decoder_steps)]:
            train(voice, half, device, 1 if smoke else steps, 2 if smoke else args.batch, smoke)
        if device == "cuda":
            print("Peak allocated GiB:", round(torch.cuda.max_memory_allocated() / 2**30, 2))
    if phase == "export":
        synthesis.export(voice)
    if phase == "compare":
        synthesis.compare(voice, args.split)
    if phase in ("wer", "utmos"):
        scoring.score(voice, args.split, phase)
    if phase == "say":
        sf.write(OUT / voice / "speech.wav", synthesis.local(voice)(args.text), 24000)


if __name__ == "__main__":
    main()
