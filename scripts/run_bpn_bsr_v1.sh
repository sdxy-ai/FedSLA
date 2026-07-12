#!/usr/bin/env bash
set -Eeuo pipefail

GPU="${GPU:-0}"
USE_CUDA="${USE_CUDA:-1}"
SEEDS="${SEEDS:-0 1}"
ROUNDS="${ROUNDS:-30}"
CONFIGS="${CONFIGS:-global single bsr_energy_prev bsr_energy_sent bsr_hybrid_sent bsr_gate_sent bsr_full}"
RESULT_ROOT="${RESULT_ROOT:-./results}"
SPLIT_DIR="${SPLIT_DIR:-./results/canonical_splits}"
LOG_ROOT="${LOG_ROOT:-./logs}"
CACHE_GRAPH_BATCHES="${CACHE_GRAPH_BATCHES:-0}"
FORCE="${FORCE:-0}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${LOG_ROOT}/bpn_bsr_v1_${ROUNDS}r_${STAMP}"
LOCK_FILE="/tmp/fedsla_gpu_${GPU}.lock"

mkdir -p "${LOG_DIR}"

exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
    echo "GPU ${GPU} is locked: ${LOCK_FILE}" >&2
    exit 2
fi


is_complete() {
    local metrics="$1"

    python - "$metrics" "$ROUNDS" <<'PY'
import sys
from pathlib import Path
import pandas as pd

path = Path(sys.argv[1])
expected = int(sys.argv[2])

if not path.is_file():
    raise SystemExit(1)

df = pd.read_csv(path)

if df.empty:
    raise SystemExit(1)

round_col = next(
    (
        column
        for column in [
            "current_round",
            "curr_round",
            "round",
        ]
        if column in df.columns
    ),
    None,
)

if round_col is None:
    raise SystemExit(1)

last_round = int(
    float(df.iloc[-1][round_col])
)

raise SystemExit(
    0
    if len(df) >= expected
    and last_round >= expected - 1
    else 1
)
PY
}


set_config() {
    local config="$1"

    MODEL="fedsla_cheb"
    ROUTE_MODE="bsr"
    ANCHOR_MODE="sent"
    SIMILARITY="hybrid"
    BAND_GATE="1"
    CLASSIFIER_ROUTE="energy_weighted"
    SPECTRAL_AGG="1"

    case "${config}" in
        global)
            MODEL="global_cheb"
            ROUTE_MODE="single"
            ANCHOR_MODE="prev_avg"
            BAND_GATE="0"
            CLASSIFIER_ROUTE="global"
            SPECTRAL_AGG="0"
            ;;
        single)
            ROUTE_MODE="single"
            ANCHOR_MODE="prev_avg"
            BAND_GATE="0"
            CLASSIFIER_ROUTE="global"
            ;;
        bsr_energy_prev)
            ANCHOR_MODE="prev_avg"
            SIMILARITY="energy"
            BAND_GATE="0"
            CLASSIFIER_ROUTE="mean"
            ;;
        bsr_energy_sent)
            ANCHOR_MODE="sent"
            SIMILARITY="energy"
            BAND_GATE="0"
            CLASSIFIER_ROUTE="mean"
            ;;
        bsr_hybrid_sent)
            ANCHOR_MODE="sent"
            SIMILARITY="hybrid"
            BAND_GATE="0"
            CLASSIFIER_ROUTE="mean"
            ;;
        bsr_hybrid_prev)
            ANCHOR_MODE="prev_avg"
            SIMILARITY="hybrid"
            BAND_GATE="0"
            CLASSIFIER_ROUTE="mean"
            ;;
        bsr_hybrid_nogate_full)
            ANCHOR_MODE="sent"
            SIMILARITY="hybrid"
            BAND_GATE="0"
            CLASSIFIER_ROUTE="energy_weighted"
            ;;
        bsr_full_prev)
            ANCHOR_MODE="prev_avg"
            SIMILARITY="hybrid"
            BAND_GATE="1"
            CLASSIFIER_ROUTE="energy_weighted"
            ;;
        bsr_gate_sent)
            ANCHOR_MODE="sent"
            SIMILARITY="hybrid"
            BAND_GATE="1"
            CLASSIFIER_ROUTE="mean"
            ;;
        bsr_full)
            ANCHOR_MODE="sent"
            SIMILARITY="hybrid"
            BAND_GATE="1"
            CLASSIFIER_ROUTE="energy_weighted"
            ;;
        *)
            echo "Unknown config: ${config}" >&2
            exit 2
            ;;
    esac
}


run_one() {
    local config="$1"
    local seed="$2"

    set_config "${config}"

    local exp="bsrv1_bpn_${config}_${ROUNDS}r_seed${seed}"
    local split="${SPLIT_DIR}/bpn_seed${seed}.json"
    local out_dir="${RESULT_ROOT}/${exp}_seed_${seed}"
    local metrics="${out_dir}/metrics.csv"
    local log_file="${LOG_DIR}/${exp}.log"

    [[ -f "${split}" ]] || {
        echo "Missing split: ${split}" >&2
        exit 1
    }

    if is_complete "${metrics}" \
        && [[ "${FORCE}" != "1" ]]; then
        echo "[SKIP] ${exp}"
        return 0
    fi

    if [[ -e "${out_dir}" ]]; then
        archive_root="${RESULT_ROOT}/_bsrv1_archives/${STAMP}"
        mkdir -p "${archive_root}"
        mv "${out_dir}" "${archive_root}/"
    fi

    echo "============================================================"
    echo "[START] config=${config}, seed=${seed}"
    echo "============================================================"

    set +e

    python run_exp.py \
        --exp "${exp}" \
        --seed "${seed}" \
        --split_file "${split}" \
        --result_root "${RESULT_ROOT}" \
        --use_cuda "${USE_CUDA}" \
        --gpuid "${GPU}" \
        --scenario graph_fl \
        --task graph_cls \
        --dataset BZR,PROTEINS,NCI1 \
        --simulation graph_fl_cross_domain \
        --clients 3 \
        --rounds "${ROUNDS}" \
        --hid_dim 64 \
        --num_layers 2 \
        --dropout 0.5 \
        --batch_size 32 \
        --local_lr 0.001 \
        --weight_decay 0.0005 \
        --global_epochs 5 \
        --agg_weight sample \
        --graph_data_on_cpu 1 \
        --cache_graph_batches "${CACHE_GRAPH_BATCHES}" \
        --algorithm fedsla \
        --model "${MODEL}" \
        --cheb_k 7 \
        --rank 1 \
        --adapter_alpha 0 \
        --adapter_epochs 0 \
        --spectral_update_agg "${SPECTRAL_AGG}" \
        --supa_beta 0.1 \
        --supa_tau 0.5 \
        --supa_start_round 1 \
        --supa_layers conv2 \
        --supa_normalize l1 \
        --supa_include_sample_weight 1 \
        --supa_center_fingerprint 1 \
        --supa_adaptive_beta 1 \
        --supa_min_beta 0 \
        --supa_mask_self 0 \
        --supa_conf_threshold 0 \
        --supa_blend_scope all \
        --supa_route_mode "${ROUTE_MODE}" \
        --supa_anchor_mode "${ANCHOR_MODE}" \
        --bsr_grid_size 21 \
        --bsr_band_edges "0,0.6666667,1.3333333,2" \
        --bsr_similarity "${SIMILARITY}" \
        --bsr_direction_weight 0.5 \
        --bsr_energy_tau 0.25 \
        --bsr_recon_ridge 0.001 \
        --bsr_band_gate "${BAND_GATE}" \
        --bsr_classifier_route "${CLASSIFIER_ROUTE}" \
        2>&1 | tee "${log_file}"

    status="${PIPESTATUS[0]}"
    set -e

    if [[ "${status}" -ne 0 ]]; then
        echo "[FAILED] ${exp}, status=${status}" \
            | tee -a "${LOG_DIR}/failed.txt"
        return "${status}"
    fi

    if ! is_complete "${metrics}"; then
        echo "[INCOMPLETE] ${exp}" \
            | tee -a "${LOG_DIR}/failed.txt"
        return 3
    fi

    echo "[OK] ${exp}" \
        | tee -a "${LOG_DIR}/finished.txt"
}


for seed in ${SEEDS}; do
    for config in ${CONFIGS}; do
        run_one "${config}" "${seed}"
    done
done

echo "BSR-v1 experiment batch finished."
echo "Logs: ${LOG_DIR}"