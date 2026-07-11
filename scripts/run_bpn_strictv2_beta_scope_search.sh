#!/usr/bin/env bash
set -Eeuo pipefail

GPU="${GPU:-0}"
USE_CUDA="${USE_CUDA:-1}"
SEEDS="${SEEDS:-0}"
BETAS="${BETAS:-0.03 0.05 0.075 0.1}"
SCOPES="${SCOPES:-all spectral}"
ROUNDS="${ROUNDS:-100}"
CACHE_GRAPH_BATCHES="${CACHE_GRAPH_BATCHES:-0}"
SPLIT_DIR="${SPLIT_DIR:-./results/canonical_splits}"
RESULT_ROOT="${RESULT_ROOT:-./results}"
LOG_ROOT="${LOG_ROOT:-./logs}"
FORCE="${FORCE:-0}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${LOG_ROOT}/bpn_strictv2_beta_scope_${STAMP}"
LOCK_FILE="/tmp/fedsla_gpu_${GPU}.lock"

mkdir -p "${LOG_DIR}"

exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
    echo "GPU ${GPU} is locked: ${LOCK_FILE}" >&2
    exit 2
fi

{
    echo "timestamp=${STAMP}"
    echo "gpu=${GPU}"
    echo "seeds=${SEEDS}"
    echo "betas=${BETAS}"
    echo "scopes=${SCOPES}"
    echo "rounds=${ROUNDS}"
    echo "cache_graph_batches=${CACHE_GRAPH_BATCHES}"
    echo "git_branch=$(git branch --show-current 2>/dev/null || true)"
    echo "git_commit=$(git rev-parse HEAD 2>/dev/null || true)"
    python --version
} > "${LOG_DIR}/metadata.txt"


is_complete() {
    local metrics="$1"

    python - "$metrics" "$ROUNDS" <<'PY'
import sys
from pathlib import Path
import pandas as pd

path = Path(sys.argv[1])
expected_rounds = int(sys.argv[2])

if not path.is_file():
    raise SystemExit(1)

try:
    df = pd.read_csv(path)
except Exception:
    raise SystemExit(1)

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
    if len(df) >= expected_rounds
    and last_round >= expected_rounds - 1
    else 1
)
PY
}


archive_existing() {
    local out_dir="$1"

    [[ -e "${out_dir}" ]] || return 0

    local archive_root
    archive_root="${RESULT_ROOT}/_strictv2opt_archives/${STAMP}"

    mkdir -p "${archive_root}"
    mv "${out_dir}" "${archive_root}/"
}


run_one() {
    local seed="$1"
    local beta="$2"
    local scope="$3"

    local beta_tag="${beta/./p}"
    local exp
    exp="strictv2opt_bpn_supa_${scope}_beta${beta_tag}_seed${seed}"

    local split_file="${SPLIT_DIR}/bpn_seed${seed}.json"
    local out_dir="${RESULT_ROOT}/${exp}_seed_${seed}"
    local metrics="${out_dir}/metrics.csv"
    local log_file="${LOG_DIR}/${exp}_seed_${seed}.log"

    [[ -f "${split_file}" ]] || {
        echo "Missing split: ${split_file}" >&2
        exit 1
    }

    if is_complete "${metrics}" \
        && [[ "${FORCE}" != "1" ]]; then
        echo "[SKIP COMPLETE] ${out_dir}"
        echo "${exp}_seed_${seed} SKIPPED_COMPLETE" \
            >> "${LOG_DIR}/finished.txt"
        return 0
    fi

    if [[ -e "${out_dir}" ]]; then
        archive_existing "${out_dir}"
    fi

    echo "============================================================"
    echo "[START] ${exp}"
    echo "seed=${seed}, beta=${beta}, scope=${scope}"
    echo "============================================================"

    set +e

    /usr/bin/time \
        -f 'Elapsed: %E\nMaxRSS: %M KB' \
        -o "${log_file}.time" \
        python run_exp.py \
            --exp "${exp}" \
            --seed "${seed}" \
            --split_file "${split_file}" \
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
            --cache_graph_batches \
                "${CACHE_GRAPH_BATCHES}" \
            --algorithm fedsla \
            --model fedsla_cheb \
            --cheb_k 7 \
            --rank 1 \
            --adapter_alpha 0 \
            --adapter_epochs 0 \
            --spectral_update_agg 1 \
            --supa_beta "${beta}" \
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
            --supa_blend_scope "${scope}" \
            2>&1 | tee "${log_file}"

    status="${PIPESTATUS[0]}"
    set -e

    if [[ "${status}" -ne 0 ]]; then
        echo "${exp}_seed_${seed} FAILED status=${status}" \
            | tee -a "${LOG_DIR}/failed.txt"
        return "${status}"
    fi

    if ! is_complete "${metrics}"; then
        echo "${exp}_seed_${seed} INCOMPLETE" \
            | tee -a "${LOG_DIR}/failed.txt"
        return 3
    fi

    echo "${exp}_seed_${seed} OK" \
        | tee -a "${LOG_DIR}/finished.txt"
}


for seed in ${SEEDS}; do
    for scope in ${SCOPES}; do
        for beta in ${BETAS}; do
            run_one "${seed}" "${beta}" "${scope}"
        done
    done
done

echo "Strict-v2 beta x blend-scope search finished."
echo "Logs: ${LOG_DIR}"