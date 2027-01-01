#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

data=data/HiASTF-mini
if [[ ! -f "$data/dataset.yaml" ]]; then
    uvx --from huggingface_hub hf download OpenSeismoAI/HiASTF-mini \
        --repo-type dataset --local-dir "$data"
fi

mkdir -p outputs
run=$(mktemp -d outputs/hiastf-mini.XXXXXXXX)
echo "Run directory: $run"

device=$(command -v nvidia-smi >/dev/null && echo "cuda" || { [[ "$(uname)" == "Darwin" && "$(uname -m)" == "arm64" ]] && echo "mps" || echo "cpu"; })
echo "Device: $device ($(uname -s) $(uname -m))"

ASTFNET_DEVICE="$device" ASTFNET_RUN_DIR="$run" \
    uv run --locked astfnet-train --data "$data" --config scripts/quickstart.yaml --skip-test

model="$run/simplecnn/version_0"
uv run --locked astfnet-evaluate --data "$data" --device "$device" \
    --config "$model/config.yaml" --checkpoint "$model/checkpoints/last.ckpt" \
    --output "$run/evaluation"
echo "Scores and plots: $run/evaluation"
