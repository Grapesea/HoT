#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: bash scripts/run_full.sh OUTPUT_DIR" >&2
    exit 2
fi

# Interpret the caller's output path before switching to the repository root.
case "$1" in
    /*) output_dir="$1" ;;
    *)  output_dir="$PWD/$1" ;;
esac
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$repo_root"
python_bin="${VIRTUAL_ENV:-$repo_root/.venv-inference}/bin/python"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=4,5
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

"$python_bin" -B -m self_consistency.generate \
    --data data/aqua-test-26b64ed.json \
    --examples data/aqua_paper_table14.json \
    --limit 254 --seed 42 --output "$output_dir"
"$python_bin" -B -m self_consistency.score "$output_dir"
