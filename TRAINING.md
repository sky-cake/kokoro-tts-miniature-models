# Training and evaluating a Kokoro voice

Kokoro-82M v1.0 generates speech and intermediate features for a selected
speaker. The training scripts adapt [Paradee-8M v1.3](https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.3)
to those examples and export one model per voice. The corpus and evaluation
use English for every speaker. British packs default to UK pronunciation and
all others default to US. You can [audition both](#compare-pronunciations).

Start with [setup](#setup) on a new machine. If you have a trained model, see [TTS usage](README.md#usage).


## Distill a new voice

1. Select a voice from `venv/bin/python pilot.py voices` and train it,
1. Distill/train it with `bash run-pilot.sh af_bella`
1. Use it with `venv/bin/python -m tts --voice af_bella --play --timings "The train leaves in five minutes."`


The runner checks CUDA, performs a small training check, generates teacher
data, trains both halves, exports ONNX and evaluates the result. With no voice
argument it defaults to `zf_xiaoyi`. Training and scoring require CUDA; the
exported voice runs on CPU.

Find the results under `artifacts/<voice>/`:

| Path | Contents |
|---|---|
| `onnx/<voice>_int8.onnx` and `onnx/config.json` | Keep these together for inference. The FP32 graph is `onnx/<voice>.onnx`. |
| `compare-val/val.html` | Listen to Kokoro and the distilled voice side by side. |
| `compare-val/benchmark.json` | File size, audio duration and single-thread throughput. |
| `compare-val/wer.json` and `compare-val/utmos.json` | Quality scores and differences from Kokoro. |
| `checkpoints/` and `pilot.log` | Best and latest training states, plus progress logs. |

Repeat the runner to resume missing teacher examples and saved training steps.
It repeats the small training check, export and validation. If GPU memory runs
low, try `BATCH=4 bash run-pilot.sh af_bella`. Move the voice's checkpoints
aside before starting a new training schedule.

### Optional: compare voices first

```bash
venv/bin/python pilot.py screen af_bella bm_george jf_alpha
venv/bin/python pilot.py rank af_bella bm_george jf_alpha
```

`screen` generates the same 50 passages per voice and writes `artifacts/screen.html`.
`rank` scores those WAVs and links transcription differences in
`artifacts/ranking/index.html`. Use the same IDs for both commands. Omitting
IDs preserves the original eight-voice comparison. Screening is independent
of training and validation.

### Compare pronunciations

For a Japanese voice such as `jf_alpha`, listen to the same speaker reading
the same 50 passages with two different phoneme sequences:

```bash
venv/bin/python pilot.py screen jf_alpha-us jf_alpha-uk
venv/bin/python pilot.py rank jf_alpha-us jf_alpha-uk
```

Check the paired samples in `artifacts/screen.html`. Use the scores to flag
unclear words, then listen for the accent, rhythm and vowel sounds you prefer.
The defaults are starting points; neither dictionary guarantees a better result
for a particular speaker.

To train and use the UK variant, for example:

```bash
bash run-pilot.sh jf_alpha-uk
venv/bin/python -m tts --voice jf_alpha-uk --play "The train stops near the park."
```

Explicit defaults reuse the base ID: `jf_alpha-us` is `jf_alpha`, and
`bf_emma-uk` is `bf_emma`. The other variant has separate audio, checkpoints
and exports, so you can train both without overwriting a model. The CLI reads
the dictionary choice from the exported configuration. A suffix selects a
trained variant; it cannot change the accent of an existing model on demand.

### Run individual stages

```bash
source venv/bin/activate
voice=af_bella
python pilot.py check
python pilot.py smoke "$voice"
python pilot.py prepare "$voice"
python pilot.py train "$voice" --batch 8 --text-steps 1200 --decoder-steps 2400
python pilot.py export "$voice"
python pilot.py compare "$voice"
python pilot.py wer "$voice"
python pilot.py utmos "$voice"
```

- **Prepare.** Capture token features, durations, pitch, loudness and 24 kHz
  audio from the same Kokoro forward pass. The 1,000 training and 400 validation
  texts come from Paradee’s deduplicated WikiText corpus. Some may have appeared
  in Paradee pretraining. `smoke` uses two examples per split and separate checkpoints.
- **Train.** Initialize both halves with the corresponding Paradee voice
  (`af_heart` or `am_puck` for US, `bf_isabella` or `bm_fable` for UK)
  and fine-tune the style vectors alongside the shared weights. The text model
  matches teacher features and prosody. The decoder learns from log-mel and
  multi-resolution spectral losses on 1.6-second crops. Every 200 updates,
  evaluate the same 32 validation examples and retain the best checkpoint per half.
- **Export and compare.** Combine the best checkpoints into FP32 and weight-only
  INT8 ONNX graphs. Compare the INT8 output with Kokoro on all 400 validation
  sentences. Targets: under 15 MB, at least 20× real time, WER increase at most
  one percentage point, and UTMOS drop at most 0.15.

## Evaluate the model

Open `artifacts/<voice>/compare-val/val.html` and listen to matched samples.
Check for changes in speaker identity, accent, timing and consonant clarity.
Whisper base measures word errors against normalized reference text;
UTMOS22-strong estimates naturalness. Neither measures accent preservation.

### Validation results

Both runs used 1,000 training sentences and the same 400 validation sentences
with 6,984 normalized reference words. Each INT8 graph was 8,461,835 bytes
and ran at 43.1× real time on one CPU thread. The changes below are the
distilled score minus the original Kokoro score, calculated before rounding.

| Voice | Whisper word errors (Kokoro → distilled) | WER change | Mean UTMOS change | Targets met |
|---|---:|---:|---:|---|
| `am_adam` | 439 → 446 | +0.10 percentage points | −0.099 | All four |
| `zf_xiaoyi` | 987 → 940 | −0.67 percentage points | −0.283 | Size, speed and WER |

`am_adam` stayed within the 0.15 naturalness threshold despite scoring lower
on 394 of 400 clips. `zf_xiaoyi` scored lower on 381 clips and missed that
threshold. The threshold applies to the mean drop across the full set.

To review `am_adam` locally, open `artifacts/am_adam/compare-val/val.html`.
The exported model and configuration are in `artifacts/am_adam/onnx/`.

### Final test

After choosing the final model, evaluate once on the 200 reserved sentences:

```bash
python pilot.py prepare "$voice" --split test
python pilot.py compare "$voice" --split test
python pilot.py wer "$voice" --split test
python pilot.py utmos "$voice" --split test
```

## Setup

Use Python 3.12 or 3.13. `requirements.txt` installs Kokoro and Misaki from
PyPI on 3.12 and from the upstream `main` branches on 3.13. The spaCy download
command selects a compatible `en_core_web_sm` model. CPU synthesis needs no
source checkouts.

Training and evaluation additionally use Paradee's training scripts and
corpus, plus the SpeechMOS scoring entry point. For a fresh setup, clone
these repositories into the listed directories. The table records the revisions
used for the example.

| Directory | Repository | Tested revision |
|---|---|---|
| `vendor/paradee` | [sahilmahendrakar/paradee](https://github.com/sahilmahendrakar/paradee) | `2de547e45da92840a636c499eb0782e988be1e47` |
| `vendor/SpeechMOS` | [tarepan/SpeechMOS](https://github.com/tarepan/SpeechMOS) | `ed25eacbfa42b99156c36ebec67a733b5dbb9b79` |

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch torchaudio
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m unittest -v
```

The example used Python 3.13 and CUDA 12.8. Choose matching PyTorch and
torchaudio wheels compatible with your driver. Model weights and the spaCy
`en_core_web_sm` package need to be available locally for offline use.

