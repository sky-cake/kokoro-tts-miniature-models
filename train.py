"""Distill one Kokoro voice into the text encoder and decoder of Paradee v1.3."""
import json
import math
import random
import sys

from corpus import OUT, SR, STUDENT, STUDENT_REV, TRAINING, asset, load, pronunciation, rows, save, signature

import torch
import torch.nn.functional as F
from torchaudio.transforms import MelSpectrogram

sys.path.insert(0, str(TRAINING / "scripts"))
from student import TextStudent, alignment
from vhead import VDecoder


def initial_style(voice):
    """Use a pretrained style matching the chosen pronunciation and f/m marker."""
    styles = {"us": {"f": "af_heart", "m": "am_puck"},
              "uk": {"f": "bf_isabella", "m": "bm_fable"}}
    return styles[pronunciation(voice)][voice[1]]


def student(half, source):
    model = (TextStudent("s+mlp", n_voices=1) if half == "text_side" else
             VDecoder(head="v2", dim=160, blocks=4, n_voices=1))
    config = json.loads(open(asset(STUDENT, "config.json")).read())
    index = config["voices"].index(source)
    state = load(asset(STUDENT, f"pytorch/{half}.pt"))["model"]
    if len(state["style"]) != len(config["voices"]):
        raise ValueError("Inconsistent v1.3 checkpoint and voice list")
    state["style"] = state["style"][index:index + 1].clone()
    model.load_state_dict(state, strict=True)
    return model


def text_loss(model, batch, device, rng):
    lengths = torch.tensor([len(r["ids"]) for r in batch])
    b, t = len(batch), int(lengths.max())
    f = max(len(r["F0"]) for r in batch) // 2
    a = torch.zeros(b, t, f)
    features = torch.zeros(b, 512, t)
    for i, r in enumerate(batch):
        n, m = len(r["ids"]), len(r["F0"]) // 2
        a[i, :n, :m] = alignment(r["pred_dur"])
        features[i, :, :n] = r["t_en"]

    def pad(key):
        return torch.nn.utils.rnn.pad_sequence([r[key] for r in batch], batch_first=True).to(device)

    dur, pitch, loud, enc = model(pad("ids"), lengths.to(device), a.to(device))
    tm = (torch.arange(t)[None] < lengths[:, None]).to(device)
    fm = (torch.arange(2 * f)[None] < torch.tensor([len(r["F0"]) for r in batch])[:, None]).to(device)
    return (F.l1_loss(dur[tm].clamp_min(1e-3).log(), pad("dur")[tm].clamp_min(1e-3).log())
            + F.l1_loss(pitch[fm], pad("F0")[fm]) / 100
            + F.l1_loss(loud[fm], pad("N")[fm])
            + ((enc - features.to(device)).abs().mean(1) * tm).sum() / tm.sum())


def crop(row, rng, frames=64):
    """Align a decoder crop with its waveform and preserve the starting pitch phase."""
    # One duration frame spans two F0/loudness frames and 600 audio samples.
    indices = torch.arange(len(row["ids"])).repeat_interleave(row["pred_dur"])
    start = rng.randint(0, max(0, len(indices) - frames))
    end = start + frames
    def padded(x, size):
        return F.pad(x, (0, size - x.shape[-1]))
    phase = (row["F0"][:2 * start].double().sum() * 300 / SR) % 1
    return (padded(row["t_en"][:, indices[start:end]].float(), frames),
            padded(row["F0"][2 * start:2 * end], 2 * frames),
            padded(row["N"][2 * start:2 * end], 2 * frames),
            padded(row["audio"][600 * start:600 * end].float() / 32767, 600 * frames),
            phase.float())


class DecoderLoss:
    def __init__(self, device):
        self.mel = MelSpectrogram(SR, n_fft=1024, hop_length=256, n_mels=80).to(device)
        self.windows = [torch.hann_window(n, device=device) for n in (64, 128, 512, 1024, 2048)]

    def __call__(self, model, batch, device, rng):
        x, pitch, loud, target, phase = [
            torch.stack(items).to(device) for items in zip(*(crop(r, rng) for r in batch))]
        pred = model(x, pitch, loud, c0=phase)
        def log_diff(a, b):
            return F.l1_loss(a.clamp_min(1e-5).log(), b.clamp_min(1e-5).log())
        loss = log_diff(self.mel(pred), self.mel(target))
        for w in self.windows:
            a, b = torch.stft(torch.cat([pred, target]), len(w), len(w) // 4,
                              window=w, return_complex=True).abs().chunk(2)
            loss = loss + (log_diff(a, b) + (a - b).norm() / b.norm().clamp_min(1e-5)) / len(self.windows)
        return loss


@torch.no_grad()
def validate(model, loss_fn, valid, device, batch):
    model.eval()
    rng = random.Random(0)
    total = 0.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device == "cuda" else []):
        torch.manual_seed(0)
        for i in range(0, len(valid), batch):
            part = valid[i:i + batch]
            total += float(loss_fn(model, part, device, rng)) * len(part)
    model.train()
    return total / len(valid)


def train(voice, half, device, steps, batch, smoke=False):
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Training requires an available CUDA GPU")
    torch.manual_seed(4060)
    rng = random.Random(4060)
    source = initial_style(voice)
    dest = OUT / voice / ("smoke" if smoke else "checkpoints") / half
    train_set = list(rows(voice, "train", 2 if smoke else None, smoke))
    valid = list(rows(voice, "val", 2 if smoke else 32, smoke))
    for r in train_set + valid:
        r.pop("d")
        if half == "text_side":
            r.pop("audio")
    model = student(half, source).to(device)
    loss_fn = text_loss if half == "text_side" else DecoderLoss(device)
    optimizer = torch.optim.AdamW([
        {"params": [model.style], "lr": 2e-3, "weight_decay": 0.},
        {"params": [p for p in model.parameters() if p is not model.style], "lr": 3e-5}
    ], betas=(.9, .99))
    settings = dict(voice=voice, source=source, half=half, steps=steps, revision=STUDENT_REV,
                    pronunciation=pronunciation(voice),
                    inputs=signature([r["ps"] for r in train_set + valid]))
    last = dest / "last.pt"
    start, best = 0, math.inf
    if last.exists() and not smoke:
        ck = load(last)
        ck["settings"].setdefault("pronunciation", "us")
        if settings != ck["settings"]:
            raise ValueError(f"Run settings changed; move {dest} before restarting")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start, best = ck["step"], ck["best"]
        rng.setstate(ck["rng"])
        torch.set_rng_state(ck["torch_rng"])
        if device == "cuda" and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"])
        print(f"{half}: resumed at {start}/{steps}")
    model.train()
    for step in range(start + 1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model, rng.sample(train_set, batch), device, rng)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 50 == 0:
            print(f"{half} {step}/{steps} train {float(loss.detach()):.4f}", flush=True)
        if step % 200 == 0 or step == steps:
            score = validate(model, loss_fn, valid, device, batch)
            if not math.isfinite(score):
                raise ValueError("Non-finite validation loss")
            ck = dict(model=model.state_dict(), settings=settings, step=step, score=score)
            if score < best:
                best = score
                save(ck, dest / "best.pt")
            save(dict(ck, best=best, optimizer=optimizer.state_dict(), rng=rng.getstate(),
                      torch_rng=torch.get_rng_state(),
                      cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None), last)
            print(f"{half} {step} validation {score:.4f}, best {best:.4f}", flush=True)
