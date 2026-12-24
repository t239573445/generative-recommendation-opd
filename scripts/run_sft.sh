#!/usr/bin/env bash
# Train a separate adapter from the original student, then evaluate the same users.
set -euo pipefail
cd "$(dirname "$0")/.."
run="${RECIF_RUN_DIR:-runs/local_product}"
python="${RECIF_PYTHON:-python3}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V2_MODEL_RUNNER=0
mkdir -p "$run"
exec 9>"$run/pipeline.lock"
flock -n 9 || { echo "This output directory is already in use" >&2; exit 1; }
resume=()
if [[ -f "$run/sft/config.json" ]]; then resume=(--resume); fi
"$python" -u -m src.train --method sft --output "$run/sft" "${resume[@]}"
[[ -s "$run/sft/completed.json" ]] || { echo "SFT paused. Re-run to resume."; exit 0; }
student=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["student"])' "$run/sft/config.json")
"$python" -u -m src.evaluate --model "$student" --adapter "$run/sft/adapter" --out "$run/supervised"
if [[ -s "$run/student/metrics.json" && -s "$run/teacher/metrics.json" && -s "$run/distilled/metrics.json" ]]; then
    "$python" scripts/compare_models.py --student "$run/student" --distilled "$run/distilled" \
        --sft "$run/supervised" --teacher "$run/teacher" --output "$run/model_comparison.json"
    "$python" scripts/export_metrics.py "$run/model_comparison.json" --out "$run/metrics.csv"
fi
