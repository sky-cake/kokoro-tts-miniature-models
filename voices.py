"""Lightweight Kokoro voice catalog helpers, safe to import from fast CLI paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
SR = 24000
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


def onnx_name(voice, quantized=True):
    """Return the voice-specific ONNX filename stored in artifacts/<voice>/onnx."""
    return f"{voice}{'_int8' if quantized else ''}.onnx"


def exported_voices():
    keys = dict.fromkeys(voice_key(f"{v}-{p}") for v in VOICES for p in PHONEMIZERS)
    return [v for v in keys if all((OUT / v / "onnx" / name).is_file()
                                   for name in ("config.json", onnx_name(v)))]
