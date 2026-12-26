# Kokoro TTS Miniature Models

Turn text into speech on your computer using a small version of a
[Kokoro voice](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md).
Each voice runs on your CPU, with no GPU required.

See the [training guide](TRAINING.md) to create a model from any of Kokoro’s 54 voices.

## Results

Each voice file is **8.46 MB**, down from about 325 MB for Kokoro. We trained
each voice on 1,000 sentences and compared both on the same 400 sentences.

| Measurement | `am_adam` | `zf_xiaoyi` | Better |
|---|---:|---:|---|
| Speech generated on one CPU thread | 47 minutes in 66 seconds | 45 minutes in 63 seconds | Higher is better |
| Speed | 43.1× real time | 43.1× real time | Higher is better |
| Word error rate (original → compact) | 6.29% → 6.39% | 14.13% → 13.46% | Lower is better |
| Predicted naturalness out of 5 (original → compact) | 4.46 → 4.37 | 3.77 → 3.48 | Higher is better |

Whisper measured word errors by transcribing the speech. Timing excludes model
loading and text preparation. [See how we measured quality.](TRAINING.md#validation-results)

## Usage

Run `tts` from the project root with a [configured environment](TRAINING.md#setup)
and an exported voice. List the voices on disk, play a sentence, or save a WAV:

```bash
venv/bin/python -m tts --list-voices
venv/bin/python -m tts --timings --play --voice am_adam -- 'Good morning!'
venv/bin/python -m tts --timings --play --voice zf_xiaoyi -- 'Good morning!'
venv/bin/python -m tts --timings --output morning.wav -- 'Good morning!' 'How did you sleep?'
venv/bin/python -m tts --timings --play --speed 0.9 <<< 'Please read this aloud.'
```

| Option | Description |
|---|---|
| `-v`, `--voice` | Select a local voice. Defaults to `zf_xiaoyi`. |
| `-p`, `--play` | Play through `ffplay` (Debian package `ffmpeg`). |
| `-o`, `--output` | Write a WAV file. Combine with `--play` to play and save. |
| `-s`, `--speed` | Set the speed multiplier from 0.25 to 4. Default: 1. |
| `-t`, `--timings` | Show model and phonemizer load times, per-string inference times and totals. |

With neither `--play` nor `--output`, the CLI writes `speech.wav`. Existing output files
are overwritten. Each quoted string can contain up to 510 phoneme characters.
The CLI loads the model once, joins strings with a 150 ms pause, and treats
piped text as one string.

In interactive Bash, use single quotes to keep `!!` literal. The `--` separator
ends CLI option parsing; Bash processes the command line before Python runs.

For repeated requests in Python, keep the voice loaded:

```python
import soundfile as sf
from synthesis import local

voice = local("zf_xiaoyi")
for i, text in enumerate(["Good morning!", "How did you sleep?"]):
    sf.write(f"clip-{i}.wav", voice(text, speed=1.0), 24000)
```
