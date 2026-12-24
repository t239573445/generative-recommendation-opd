#!/usr/bin/env bash
# Distill, evaluate the three models, then rerank both student beams.
set -euo pipefail
cd "$(dirname "$0")/.."
run="${RECIF_RUN_DIR:-runs/local_product}"
python="${RECIF_PYTHON:-python3}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V2_MODEL_RUNNER=0
mkdir -p "$run"
exec 9>"$run/pipeline.lock"
flock -n 9 || { echo "This output directory is already in use" >&2; exit 1; }

if [[ ! -s data/processed/eval.jsonl ]]; then
    echo "Missing evaluation data. Run scripts/prepare_data.py first." >&2
    exit 1
fi

resume=()
if [[ -f "$run/opd/config.json" ]]; then resume=(--resume); fi
"$python" -u -m src.train --output "$run/opd" "${resume[@]}"
adapter="$run/opd/adapter"
[[ -s "$adapter/adapter_model.safetensors" ]] || { echo "Training paused. Re-run to resume."; exit 0; }

# Reuse the exact model paths and catalog resolved by the training entry point.
read_training_setting() {
    "$python" -c 'import json, sys
with open(sys.argv[1]) as config:
    print(json.load(config)[sys.argv[2]])' "$run/opd/config.json" "$1"
}
student=$(read_training_setting student)
teacher=$(read_training_setting teacher)
catalog=$(read_training_setting catalog)

for role in student distilled teacher; do
    model=$student
    args=()
    case "$role" in
        distilled) args=(--adapter "$adapter") ;;
        teacher) model=$teacher ;;
    esac
    "$python" -u -m src.evaluate --model "$model" --catalog "$catalog" --out "$run/$role" "${args[@]}"
done

control=()
if [[ -s "$run/supervised/metrics.json" ]]; then control=(--sft "$run/supervised"); fi
"$python" scripts/compare_models.py "${control[@]}" --student "$run/student" --distilled "$run/distilled" \
    --teacher "$run/teacher" --output "$run/model_comparison.json"
"$python" scripts/export_metrics.py "$run/model_comparison.json" --out "$run/metrics.csv"
"$python" -u -m src.rerank --run "$run"
"$python" scripts/plot_results.py --comparison "$run/model_comparison.json" \
    --reranking "$run/reranking.csv" --out "$run"
