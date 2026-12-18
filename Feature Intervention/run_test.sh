#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
BA_DATASET="${1:?Supply the accepted frozen dataset directory relative to the repository}"
BA_SELECTION="${2:?Supply its Discovery selection run id}"
BA_RUN="${3:?Supply a new main run id}"
BA_MODE="${4:-run}"
BA_DEVICES="${BA_TEST_DEVICES:-0}"
if [[ "$BA_MODE" != run && "$BA_MODE" != --prepare-only ]]; then
    printf 'Use --prepare-only for a CPU preflight.\n' >&2
    exit 2
fi
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 PYTHONUNBUFFERED=1
python - "$BA_DATASET" "$BA_SELECTION" "$BA_RUN" "$BA_MODE" <<'PY'
import sys,json,re
from shared.common import dataset_sha256, ROOT, WORK,safe,sha
assert re.fullmatch(r'[A-Za-z0-9_-]+',sys.argv[2]),'Use a simple selection id'
assert re.fullmatch(r'[A-Za-z0-9_-]+',sys.argv[3]),'Use a simple run id'
dataset=safe(ROOT / sys.argv[1])
anchors=set()
for model in ['Qwen3-8B','Qwen3-8B-Base']:
    folder=safe(WORK/'outputs'/('discovery_'+sys.argv[2]+'_'+model))
    selection=json.loads((folder/'completed.json').read_text())
    assert selection['model']==model and selection['scope']=='frozen_discovery_selection'
    assert selection['feature_selection_complete'] and selection['layer']==14
    assert selection['dataset_records_sha256']==sha(dataset/'discovery/records.jsonl')
    assert selection['dataset_variants_sha256']==sha(dataset/'discovery/variants.jsonl')
    anchor=selection.get('anchor','sentence_end')
    assert anchor in ('sentence_end','focus_and_sentence_end'),anchor
    anchors.add(anchor)
    if anchor=='focus_and_sentence_end':
        assert selection['dataset_sha256']==dataset_sha256(dataset)
        assert selection['selected_features_sha256']==sha(folder/'selected_features.json')
    target=safe(WORK/'outputs'/('intervention_'+sys.argv[3]+'_'+model))
    assert not (target/'completed.json').exists(),'Completed result must not be overwritten'
assert len(anchors)==1,'Both models must use the same anchor protocol in a joint run'
print(anchors.pop())
PY
mkdir -p logs
run_model() {
    local model=$1 gpu=$2
    shift 2
    CUDA_VISIBLE_DEVICES="$gpu" python -u -B -m interventions.intervene_selected_main --model "$model" \
        --dataset "$BA_DATASET" --selection-run "$BA_SELECTION" --run-id "$BA_RUN" --split test "$@" \
        >> "logs/main_${BA_RUN}_${model}.log" 2>&1
}
if [[ "$BA_MODE" == --prepare-only ]]; then
    run_model Qwen3-8B "" --prepare-only
    run_model Qwen3-8B-Base "" --prepare-only
    printf 'CPU preflight complete for both models.\n'
elif [[ "$BA_DEVICES" =~ ^[0-9]+$ ]]; then
    run_model Qwen3-8B "$BA_DEVICES"
    run_model Qwen3-8B-Base "$BA_DEVICES"
elif [[ "$BA_DEVICES" =~ ^([0-9]+),([0-9]+)$ ]]; then
    first="${BASH_REMATCH[1]}"
    second="${BASH_REMATCH[2]}"
    if [[ "$first" == "$second" ]]; then
        printf 'Use two different devices for parallel execution.\n' >&2
        exit 2
    fi
    run_model Qwen3-8B "$first" &
    pid0=$!
    run_model Qwen3-8B-Base "$second" &
    pid1=$!
    status=0
    wait "$pid0" || status=1
    wait "$pid1" || status=1
    exit "$status"
else
    printf 'Set BA_TEST_DEVICES to one device index or two comma-separated device indices.\n' >&2
    exit 2
fi
