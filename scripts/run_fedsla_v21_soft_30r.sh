#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "$0")/.."

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

GPU="${GPU:-0}"
DATASETS="${DATASETS:-PROTEINS NCI1 DD}"
CLIENTS="${CLIENTS:-10}"
ROUNDS="${ROUNDS:-30}"
SEEDS="${SEEDS:-0 1 2}"
METHODS="${METHODS:-soft soft_ema_anchor}"
FORCE="${FORCE:-0}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"

# Keep the v2.0 model capacity and local training settings frozen.
SP_K="${SP_K:-7}"
SP_FEATURE_NORM="${SP_FEATURE_NORM:-graph_fro}"
SP_SIGNATURE_MODE="${SP_SIGNATURE_MODE:-log_delta}"
SP_MAX_BATCHES="${SP_MAX_BATCHES:-0}"

SPECTRAL_READOUT_K="${SPECTRAL_READOUT_K:-5}"
SPECTRAL_READOUT_RANK="${SPECTRAL_READOUT_RANK:-2}"
SPECTRAL_GAMMA_MAX="${SPECTRAL_GAMMA_MAX:-0.2}"
SPECTRAL_MAX_RESIDUAL_RATIO="${SPECTRAL_MAX_RESIDUAL_RATIO:-1.0}"

SPECTRAL_GATE_TAU="${SPECTRAL_GATE_TAU:-1.0}"
SPECTRAL_GATE_START_ROUND="${SPECTRAL_GATE_START_ROUND:-1}"
SPECTRAL_GATE_MIN_SCALE="${SPECTRAL_GATE_MIN_SCALE:-1e-8}"

SPECTRAL_EPOCHS="${SPECTRAL_EPOCHS:-2}"
SPECTRAL_LR="${SPECTRAL_LR:-0.005}"
SPECTRAL_WEIGHT_DECAY="${SPECTRAL_WEIGHT_DECAY:-0.0001}"
SPECTRAL_TRAIN_MAX_BATCHES="${SPECTRAL_TRAIN_MAX_BATCHES:-0}"
SPECTRAL_VAL_MAX_BATCHES="${SPECTRAL_VAL_MAX_BATCHES:-0}"

# Strict isolation from v2.0: use the same official validation source.
SPECTRAL_GATE_EVAL_SOURCE="${SPECTRAL_GATE_EVAL_SOURCE:-official_val}"

# Continuous score.
SPECTRAL_SOFT_TAU_F1="${SPECTRAL_SOFT_TAU_F1:-0.005}"
SPECTRAL_SOFT_TAU_LOSS="${SPECTRAL_SOFT_TAU_LOSS:-0.01}"
SPECTRAL_SOFT_LOSS_WEIGHT="${SPECTRAL_SOFT_LOSS_WEIGHT:-0.5}"
SPECTRAL_SOFT_MIN_GAMMA="${SPECTRAL_SOFT_MIN_GAMMA:-1e-8}"

LOG_ROOT="logs/fedsla_v21_soft_${ROUNDS}r"
mkdir -p "${LOG_ROOT}"

is_complete() {
    local directory="$1"

    "${PYTHON_BIN}" - \
        "${directory}" \
        "${ROUNDS}" \
        "${CLIENTS}" <<'PY'
import json
import sys
from pathlib import Path

import pandas as pd

directory = Path(sys.argv[1])
rounds = int(sys.argv[2])
clients = int(sys.argv[3])

metrics_path = directory / "metrics.csv"
client_path = directory / "client_metrics.csv"
audit_path = directory / "soft_gate_audit.jsonl"

if (
    not metrics_path.is_file()
    or not client_path.is_file()
    or not audit_path.is_file()
):
    raise SystemExit(1)

metrics = pd.read_csv(metrics_path)
clients_frame = pd.read_csv(client_path)

round_column = next(
    (
        name
        for name in (
            "current_round",
            "curr_round",
            "round",
        )
        if name in metrics.columns
    ),
    None,
)
client_round_column = next(
    (
        name
        for name in (
            "current_round",
            "curr_round",
            "round",
        )
        if name in clients_frame.columns
    ),
    None,
)
client_id_column = next(
    (
        name
        for name in (
            "client_id",
            "client",
            "client_idx",
            "cid",
        )
        if name in clients_frame.columns
    ),
    None,
)

if (
    round_column is None
    or client_round_column is None
    or client_id_column is None
):
    raise SystemExit(1)

records = [
    json.loads(line)
    for line in audit_path.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

pairs = {
    (
        int(item["round"]),
        int(item["client_id"]),
    )
    for item in records
}

valid = (
    metrics[round_column].nunique() >= rounds
    and clients_frame[
        client_round_column
    ].nunique() >= rounds
    and clients_frame[
        client_id_column
    ].nunique() == clients
    and len(pairs) >= rounds * clients
)

raise SystemExit(
    0 if valid else 1
)
PY
}

run_one() {
    local dataset="$1"
    local seed="$2"
    local method="$3"

    local dataset_lower
    dataset_lower="$(
        printf '%s' "${dataset}" |
        tr '[:upper:]' '[:lower:]'
    )"

    local ema_mu
    local max_step
    local anchor_lambda
    local anchor_norm_lambda
    local prefix

    case "${method}" in
        soft)
            prefix="topo10_fedsla_v21_soft_30r"
            ema_mu="0.0"
            max_step="1.0"
            anchor_lambda="0.0"
            anchor_norm_lambda="0.0"
            ;;
        soft_ema_anchor)
            prefix="topo10_fedsla_v21_soft_ema_anchor_30r"
            ema_mu="0.8"
            max_step="0.03"
            anchor_lambda="0.001"
            anchor_norm_lambda="0.00001"
            ;;
        *)
            echo "[FATAL] Unsupported METHOD=${method}" >&2
            exit 2
            ;;
    esac

    local split_file
    split_file="results/canonical_splits/topo_${dataset}${CLIENTS}_seed${seed}.json"

    if [[ ! -f "${split_file}" ]]; then
        echo "[FATAL] Missing split: ${split_file}" >&2
        exit 3
    fi

    local exp
    exp="${prefix}_${dataset_lower}_hytg_sp_gin_soft_v21_${ROUNDS}r"

    local result_dir
    result_dir="results/${exp}_seed_${seed}"

    local log_path
    log_path="${LOG_ROOT}/${exp}_seed_${seed}.log"

    if is_complete "${result_dir}" && [[ "${FORCE}" != "1" ]]; then
        echo "[SKIP COMPLETE] ${result_dir}"
        return
    fi

    # A complete result is skipped above. Any remaining directory is partial
    # or explicitly forced, so archive it to prevent duplicate CSV/JSONL rows.
    if [[ -d "${result_dir}" ]]; then
        mv \
          "${result_dir}" \
          "${result_dir}.archive_$(date +%Y%m%d_%H%M%S)"
    fi

    echo
    echo "================================================================================"
    echo "FedSLA v2.1 soft development run"
    echo "dataset=${dataset} seed=${seed} method=${method}"
    echo "rounds=${ROUNDS} clients=${CLIENTS}"
    echo "ema_mu=${ema_mu} max_step=${max_step}"
    echo "anchor_lambda=${anchor_lambda}"
    echo "result=${result_dir}"
    echo "================================================================================"

    FORCE=1 \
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
    SPECTRAL_SOFT_EMA_MU="${ema_mu}" \
    SPECTRAL_SOFT_MAX_STEP="${max_step}" \
    SPECTRAL_SOFT_MIN_GAMMA="${SPECTRAL_SOFT_MIN_GAMMA}" \
    SPECTRAL_ANCHOR_LAMBDA="${anchor_lambda}" \
    SPECTRAL_ANCHOR_NORM_LAMBDA="${anchor_norm_lambda}" \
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

    if ! is_complete "${result_dir}"; then
        echo "[FATAL] Incomplete output: ${result_dir}" >&2
        exit 4
    fi
}

for dataset in ${DATASETS}; do
    for method in ${METHODS}; do
        for seed in ${SEEDS}; do
            run_one \
                "${dataset}" \
                "${seed}" \
                "${method}"
        done
    done
done

echo
echo "[DONE] FedSLA v2.1 soft development matrix completed."
