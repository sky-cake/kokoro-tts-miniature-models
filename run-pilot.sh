#!/usr/bin/env bash
# Distill one Kokoro voice into a compact CPU model. Each stage releases GPU memory on exit.
set -euo pipefail
export ORT_DISABLE_TELEMETRY=1
cd -- "$(dirname -- "$0")"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo "Usage: bash run-pilot.sh [VOICE]  (default: zf_xiaoyi)"
    echo "Train on CUDA, export INT8 ONNX and evaluate on 400 validation texts."
    echo "List Kokoro IDs: venv/bin/python pilot.py voices"
    echo "Optional pronunciation suffix: -us or -uk (example: jf_alpha-uk)."
    echo "Set BATCH to change the training batch size (default: 8)."
    exit 0
fi
voice=${1-zf_xiaoyi}
# Validate before using the ID in the log path or starting any GPU work.
if (( $# > 1 )) || ! voice=$(venv/bin/python -c '
import sys
from corpus import voice_key
try:
    print(voice_key(sys.argv[1]))
except ValueError as exc:
    sys.exit(str(exc))
' "$voice"); then
    echo "Expected one Kokoro voice ID. List IDs with: venv/bin/python pilot.py voices" >&2
    exit 2
fi
batch=${BATCH:-8}
log="artifacts/$voice/pilot.log"
mkdir -p "artifacts/$voice"

run() {
    printf '\n[%s] %s\n' "$(date -Is)" "$*" | tee -a "$log"
    venv/bin/python -u pilot.py "$@" 2>&1 | tee -a "$log"
}

run check
run smoke "$voice"
run prepare "$voice"
run train "$voice" --batch "$batch"
run export "$voice"
run compare "$voice" --split val
run wer "$voice" --split val
run utmos "$voice" --split val
printf '\nReview artifacts/%s/compare-val/val.html before testing.\n' "$voice"
