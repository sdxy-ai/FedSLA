#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

GPU="${GPU:-0}"
DATASETS="${DATASETS:-PROTEINS NCI1 DD}"
CLIENTS="${CLIENTS:-10}"
ROUNDS="${ROUNDS:-100}"
SEEDS="${SEEDS:-0 1 2}"
FORCE="${FORCE:-0}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"
PREFIX="${PREFIX:-topo10_fedsla_v21_full_${ROUNDS}r}"

SP_K="${SP_K:-7}"
SP_FEATURE_NORM="${SP_FEATURE_NORM:-graph_fro}"
SP_SIGNATURE_MODE="${SP_SIGNATURE_MODE:-log_delta}"
SP_MAX_BATCHES="${SP_MAX_BATCHES:-0}"

SPECTRAL_READOUT_K="${SPECTRAL_READOUT_K:-5}"
SPECTRAL_READOUT_RANK="${SPECTRAL_READOUT_RANK:-2}"
SPECTRAL_GAMMA_MAX="${SPECTRAL_GAMMA_MAX:-0.2}"
SPECTRAL_MAX_RESIDUAL_RATIO="${SPECTRAL_MAX_RESIDUAL_RATIO:-1.0}"
SPECTRAL_EPOCHS="${SPECTRAL_EPOCHS:-2}"
SPECTRAL_LR="${SPECTRAL_LR:-0.005}"
SPECTRAL_WEIGHT_DECAY="${SPECTRAL_WEIGHT_DECAY:-0.0001}"
SPECTRAL_TRAIN_MAX_BATCHES="${SPECTRAL_TRAIN_MAX_BATCHES:-0}"
SPECTRAL_VAL_MAX_BATCHES="${SPECTRAL_VAL_MAX_BATCHES:-0}"
SPECTRAL_GATE_EVAL_SOURCE="${SPECTRAL_GATE_EVAL_SOURCE:-official_val}"

SPECTRAL_SOFT_TAU_F1="${SPECTRAL_SOFT_TAU_F1:-0.005}"
SPECTRAL_SOFT_TAU_LOSS="${SPECTRAL_SOFT_TAU_LOSS:-0.01}"
SPECTRAL_SOFT_LOSS_WEIGHT="${SPECTRAL_SOFT_LOSS_WEIGHT:-0.5}"
SPECTRAL_SOFT_EMA_MU="${SPECTRAL_SOFT_EMA_MU:-0.8}"
SPECTRAL_SOFT_MAX_STEP="${SPECTRAL_SOFT_MAX_STEP:-0.03}"
SPECTRAL_SOFT_MIN_GAMMA="${SPECTRAL_SOFT_MIN_GAMMA:-1e-8}"
SPECTRAL_ANCHOR_LAMBDA="${SPECTRAL_ANCHOR_LAMBDA:-0.001}"
SPECTRAL_ANCHOR_NORM_LAMBDA="${SPECTRAL_ANCHOR_NORM_LAMBDA:-0.00001}"

LOG_ROOT="logs/fedsla_v21_full_${ROUNDS}r"
mkdir -p "${LOG_ROOT}"

is_complete() {
    local directory="$1"
    "${PYTHON_BIN}" - "${directory}" "${ROUNDS}" "${CLIENTS}" <<'PY'
import json, sys
from pathlib import Path
import pandas as pd

directory = Path(sys.argv[1])
rounds = int(sys.argv[2])
clients = int(sys.argv[3])
m = directory / "metrics.csv"
c = directory / "client_metrics.csv"
a = directory / "soft_gate_audit.jsonl"
if not (m.is_file() and c.is_file() and a.is_file()):
    raise SystemExit(1)

mf = pd.read_csv(m)
cf = pd.read_csv(c)

def col(frame, names):
    for n in names:
        if n in frame.columns:
            return n
    raise SystemExit(1)

mr = col(mf, ("current_round", "curr_round", "round"))
cr = col(cf, ("current_round", "curr_round", "round"))
cc = col(cf, ("client_id", "client", "client_idx", "cid"))

records = [
    json.loads(line)
    for line in a.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
pairs = {
    (int(x["round"]), int(x["client_id"]))
    for x in records
    if 0 <= int(x["round"]) < rounds
}

ok = (
    mf[mr].nunique() >= rounds
    and cf[cr].nunique() >= rounds
    and cf[cc].nunique() == clients
    and len(pairs) >= rounds * clients
)
raise SystemExit(0 if ok else 1)
PY
}

for dataset in ${DATASETS}; do
    dataset_lower="$(printf '%s' "${dataset}" | tr '[:upper:]' '[:lower:]')"
    for seed in ${SEEDS}; do
        split_file="results/canonical_splits/topo_${dataset}${CLIENTS}_seed${seed}.json"
        [[ -f "${split_file}" ]] || {
            echo "[FATAL] Missing split: ${split_file}" >&2
            exit 3
        }

        exp="${PREFIX}_${dataset_lower}_hytg_sp_gin_soft_v21_${ROUNDS}r"
        result_dir="results/${exp}_seed_${seed}"
        log_path="${LOG_ROOT}/${exp}_seed_${seed}.log"

        if is_complete "${result_dir}" && [[ "${FORCE}" != "1" ]]; then
            echo "[SKIP COMPLETE] ${result_dir}"
            continue
        fi

        if [[ -d "${result_dir}" ]]; then
            mv "${result_dir}" "${result_dir}.archive_$(date +%Y%m%d_%H%M%S)"
        fi

        echo "================================================================================"
        echo "dataset=${dataset} seed=${seed} rounds=${ROUNDS}"
        echo "result=${result_dir}"
        echo "================================================================================"

        PYTHONHASHSEED="${seed}" \
        CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG}" \
        OMP_NUM_THREADS="${OMP_NUM_THREADS}" \
        MKL_NUM_THREADS="${MKL_NUM_THREADS}" \
        SPECTRAL_READOUT_K="${SPECTRAL_READOUT_K}" \
        SPECTRAL_READOUT_RANK="${SPECTRAL_READOUT_RANK}" \
        SPECTRAL_GAMMA_MAX="${SPECTRAL_GAMMA_MAX}" \
        SPECTRAL_MAX_RESIDUAL_RATIO="${SPECTRAL_MAX_RESIDUAL_RATIO}" \
        SPECTRAL_EPOCHS="${SPECTRAL_EPOCHS}" \
        SPECTRAL_LR="${SPECTRAL_LR}" \
        SPECTRAL_WEIGHT_DECAY="${SPECTRAL_WEIGHT_DECAY}" \
        SPECTRAL_TRAIN_MAX_BATCHES="${SPECTRAL_TRAIN_MAX_BATCHES}" \
        SPECTRAL_VAL_MAX_BATCHES="${SPECTRAL_VAL_MAX_BATCHES}" \
        SPECTRAL_GATE_EVAL_SOURCE="${SPECTRAL_GATE_EVAL_SOURCE}" \
        SPECTRAL_SOFT_TAU_F1="${SPECTRAL_SOFT_TAU_F1}" \
        SPECTRAL_SOFT_TAU_LOSS="${SPECTRAL_SOFT_TAU_LOSS}" \
        SPECTRAL_SOFT_LOSS_WEIGHT="${SPECTRAL_SOFT_LOSS_WEIGHT}" \
        SPECTRAL_SOFT_EMA_MU="${SPECTRAL_SOFT_EMA_MU}" \
        SPECTRAL_SOFT_MAX_STEP="${SPECTRAL_SOFT_MAX_STEP}" \
        SPECTRAL_SOFT_MIN_GAMMA="${SPECTRAL_SOFT_MIN_GAMMA}" \
        SPECTRAL_ANCHOR_LAMBDA="${SPECTRAL_ANCHOR_LAMBDA}" \
        SPECTRAL_ANCHOR_NORM_LAMBDA="${SPECTRAL_ANCHOR_NORM_LAMBDA}" \
        "${PYTHON_BIN}" run_exp.py \
            --exp "${exp}" \
            --seed "${seed}" \
            --split_file "${split_file}" \
            --result_root ./results \
            --use_cuda 1 \
            --gpuid "${GPU}" \
            --scenario graph_fl \
            --task graph_cls \
            --dataset "${dataset}" \
            --simulation graph_fl_topology_skew \
            --clients "${CLIENTS}" \
            --split 0.6-0.2-0.2 \
            --train_val_test 0.6-0.2-0.2 \
            --rounds "${ROUNDS}" \
            --client_frac 1.0 \
            --global_epochs 5 \
            --batch_size 32 \
            --hid_dim 64 \
            --num_layers 2 \
            --dropout 0.5 \
            --local_lr 0.001 \
            --weight_decay 0.0005 \
            --agg_weight sample \
            --graph_data_on_cpu 1 \
            --cache_graph_batches 1 \
            --algorithm hytg_sp_gin_soft_v21 \
            --model gin \
            --sp_k "${SP_K}" \
            --sp_eps 0.00000001 \
            --sp_feature_norm "${SP_FEATURE_NORM}" \
            --sp_signature_mode "${SP_SIGNATURE_MODE}" \
            --sp_max_batches "${SP_MAX_BATCHES}" \
            --hytg_seq_length 5 \
            --hytg_split_start 5 \
            --hytg_split_dispersion 0.35 \
            --hytg_split_gain_min 0.10 \
            --hytg_min_cluster_size 2 \
            --hytg_max_clusters 1 \
            --hytg_standardize 0 \
            --hytg_common_init 1 \
            2>&1 | tee "${log_path}"

        is_complete "${result_dir}" || {
            echo "[FATAL] Incomplete output: ${result_dir}" >&2
            exit 4
        }
    done
done

echo "[DONE] FedSLA v2.1 full ${ROUNDS}-round matrix completed."
