#!/usr/bin/env bash
set -euo pipefail

# FedSLA-BSR ablation runner with Safe Adapter support.
#
# Main new variant:
#   bsr_safe_adapter
#     1) warmup with the global branch only;
#     2) train the global branch with adapter_scale=0;
#     3) train the local rank-4 adapter after the global stage;
#     4) select gamma from local validation Macro-F1;
#     5) upload only the shared global state.
#
# Recommended development run:
#   GPU=0 DATASET=PROTEINS CLIENTS=5 ROUNDS=100 SEEDS="3" \
#   VARIANTS="bsr_only bsr_safe_adapter" FORCE=0 \
#   bash scripts/run_fedsla_bsr_full_ablation_v2.sh

GPU="${GPU:-0}"
USE_CUDA="${USE_CUDA:-1}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"

DATASET="${DATASET:-PROTEINS}"
CLIENTS="${CLIENTS:-5}"
ROUNDS="${ROUNDS:-100}"
SEEDS="${SEEDS:-0 1 2}"
VARIANTS="${VARIANTS:-bsr_only bsr_safe_adapter}"

RESULT_ROOT="${RESULT_ROOT:-./results}"
SPLIT_DIR="${SPLIT_DIR:-./results/canonical_splits}"
FORCE="${FORCE:-0}"

HID_DIM="${HID_DIM:-64}"
NUM_LAYERS="${NUM_LAYERS:-2}"
DROPOUT="${DROPOUT:-0.5}"
BATCH_SIZE="${BATCH_SIZE:-32}"
LOCAL_LR="${LOCAL_LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0005}"
CHEB_K="${CHEB_K:-7}"

SUPA_BETA="${SUPA_BETA:-0.5}"
SUPA_TAU="${SUPA_TAU:-0.5}"
BSR_GRID_SIZE="${BSR_GRID_SIZE:-21}"
BSR_BAND_EDGES="${BSR_BAND_EDGES:-0,0.6666667,1.3333333,2}"
BSR_DIRECTION_WEIGHT="${BSR_DIRECTION_WEIGHT:-0.5}"
BSR_ENERGY_TAU="${BSR_ENERGY_TAU:-0.25}"
BSR_RECON_RIDGE="${BSR_RECON_RIDGE:-0.001}"

SAVE_SPECTRAL="${SAVE_SPECTRAL:-0}"
GRAPH_DATA_ON_CPU="${GRAPH_DATA_ON_CPU:-1}"
CACHE_GRAPH_BATCHES="${CACHE_GRAPH_BATCHES:-1}"
BSR_SAVE_ROUTES="${BSR_SAVE_ROUTES:-1}"
BSR_SAVE_ROUTE_EVERY="${BSR_SAVE_ROUTE_EVERY:-1}"

DATASET_LOWER="$(echo "${DATASET}" | tr '[:upper:]' '[:lower:]')"
LOG_DIR="${LOG_DIR:-logs/fedsla_bsr_v2_${DATASET_LOWER}${CLIENTS}_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${LOG_DIR}" "${RESULT_ROOT}"

check_variant() {
    case "$1" in
        bsr_global4|bsr_global6|bsr_only|bsr_head|bsr_adapter|bsr_full|bsr_safe_adapter|bsr_safe_adapter_5p1) ;;
        *)
            echo "[ERROR] Unsupported variant: $1" >&2
            exit 2
            ;;
    esac
}

run_one() {
    local variant="$1"
    local seed="$2"
    check_variant "${variant}"

    local split_file="${SPLIT_DIR}/topo_${DATASET}${CLIENTS}_seed${seed}.json"
    local exp="topo${CLIENTS}_fedsla_fullv2_${DATASET_LOWER}_${variant}_${ROUNDS}r"
    local out_dir="${RESULT_ROOT}/${exp}_seed_${seed}"
    local log_file="${LOG_DIR}/${exp}_seed_${seed}.log"

    if [[ ! -f "${split_file}" ]]; then
        echo "[ERROR] Missing canonical split: ${split_file}" >&2
        exit 3
    fi

    if [[ -f "${out_dir}/metrics.csv" && "${FORCE}" != "1" ]]; then
        echo "[SKIP] ${out_dir}/metrics.csv already exists"
        return 0
    fi

    local rank adapter_alpha adapter_reg adapter_epochs global_epochs local_head
    local safe_adapter adapter_warmup_rounds adapter_gate_metric
    local adapter_scale_candidates

    safe_adapter=0
    adapter_warmup_rounds=0
    adapter_gate_metric="accuracy"
    adapter_scale_candidates="0,0.1,0.25,0.5,1.0"

    case "${variant}" in
        bsr_global4)
            rank=1
            adapter_alpha=0
            adapter_reg=0
            adapter_epochs=0
            global_epochs=4
            local_head=0
            ;;
        bsr_global6)
            # Matched-compute control for 5+1 Safe Adapter.
            rank=1
            adapter_alpha=0
            adapter_reg=0
            adapter_epochs=0
            global_epochs=6
            local_head=0
            ;;
        bsr_only)
            rank=1
            adapter_alpha=0
            adapter_reg=0
            adapter_epochs=0
            global_epochs=5
            local_head=0
            ;;
        bsr_head)
            rank=1
            adapter_alpha=0
            adapter_reg=0
            adapter_epochs=1
            global_epochs=4
            local_head=1
            ;;
        bsr_adapter)
            rank=4
            adapter_alpha=1
            adapter_reg=0.0001
            adapter_epochs=1
            global_epochs=4
            local_head=0
            ;;
        bsr_full)
            rank=4
            adapter_alpha=1
            adapter_reg=0.0001
            adapter_epochs=1
            global_epochs=4
            local_head=1
            ;;
        bsr_safe_adapter)
            rank=4
            adapter_alpha=1
            adapter_reg=0.0001
            adapter_epochs=1
            global_epochs=4
            local_head=0
            safe_adapter=1
            adapter_warmup_rounds=5
            adapter_gate_metric="macro_f1"
            adapter_scale_candidates="0,0.1,0.25,0.5,1.0"
            ;;
        bsr_safe_adapter_5p1)
            # Final candidate:
            # preserve all 5 shared epochs, followed by
            # one private Safe Adapter epoch.
            rank=4
            adapter_alpha=1
            adapter_reg=0.0001
            adapter_epochs=1
            global_epochs=5
            local_head=0
            safe_adapter=1
            adapter_warmup_rounds=5
            adapter_gate_metric="macro_f1"
            adapter_scale_candidates="0,0.1,0.25,0.5,1.0"
            ;;
    esac

    echo "================================================================"
    echo "Experiment      : ${exp}_seed_${seed}"
    echo "Dataset/clients : ${DATASET}/${CLIENTS}"
    echo "Variant         : ${variant}"
    echo "Rounds/seed     : ${ROUNDS}/${seed}"
    echo "Split           : ${split_file}"
    echo "Epoch budget    : global=${global_epochs}, local=${adapter_epochs}"
    echo "Adapter         : rank=${rank}, alpha=${adapter_alpha}, reg=${adapter_reg}"
    echo "Local head      : ${local_head}"
    echo "Safe adapter    : ${safe_adapter}"
    echo "Warmup          : ${adapter_warmup_rounds}"
    echo "Gate metric     : ${adapter_gate_metric}"
    echo "Gate candidates : ${adapter_scale_candidates}"
    echo "Output          : ${out_dir}"
    echo "================================================================"

    mkdir -p "${out_dir}/bsr_routes"

    BSR_SAVE_ROUTES="${BSR_SAVE_ROUTES}" \
    BSR_SAVE_ROUTE_EVERY="${BSR_SAVE_ROUTE_EVERY}" \
    BSR_ROUTE_DIR="${out_dir}/bsr_routes" \
    "${PYTHON_BIN}" run_exp.py \
        --exp "${exp}" \
        --seed "${seed}" \
        --split_file "${split_file}" \
        --result_root "${RESULT_ROOT}" \
        --use_cuda "${USE_CUDA}" \
        --gpuid "${GPU}" \
        --scenario graph_fl \
        --task graph_cls \
        --dataset "${DATASET}" \
        --simulation graph_fl_topology_skew \
        --clients "${CLIENTS}" \
        --split 0.6-0.2-0.2 \
        --train_val_test 0.6-0.2-0.2 \
        --algorithm fedsla \
        --model fedsla_cheb \
        --rounds "${ROUNDS}" \
        --client_frac 1.0 \
        --hid_dim "${HID_DIM}" \
        --num_layers "${NUM_LAYERS}" \
        --dropout "${DROPOUT}" \
        --batch_size "${BATCH_SIZE}" \
        --local_lr "${LOCAL_LR}" \
        --weight_decay "${WEIGHT_DECAY}" \
        --cheb_k "${CHEB_K}" \
        --rank "${rank}" \
        --adapter_alpha "${adapter_alpha}" \
        --adapter_reg "${adapter_reg}" \
        --adapter_epochs "${adapter_epochs}" \
        --global_epochs "${global_epochs}" \
        --local_head "${local_head}" \
        --upload_adapter 0 \
        --safe_adapter "${safe_adapter}" \
        --adapter_scale_candidates "${adapter_scale_candidates}" \
        --adapter_warmup_rounds "${adapter_warmup_rounds}" \
        --adapter_gate_metric "${adapter_gate_metric}" \
        --agg_weight sample \
        --spectral_update_agg 1 \
        --supa_beta "${SUPA_BETA}" \
        --supa_tau "${SUPA_TAU}" \
        --supa_start_round 1 \
        --supa_layers conv2 \
        --supa_normalize l1 \
        --supa_include_sample_weight 1 \
        --supa_center_fingerprint 0 \
        --supa_mask_self 0 \
        --supa_adaptive_beta 1 \
        --supa_min_beta 0 \
        --supa_conf_threshold 0 \
        --supa_blend_scope all \
        --supa_route_mode bsr \
        --supa_anchor_mode sent \
        --bsr_grid_size "${BSR_GRID_SIZE}" \
        --bsr_band_edges "${BSR_BAND_EDGES}" \
        --bsr_similarity hybrid \
        --bsr_direction_weight "${BSR_DIRECTION_WEIGHT}" \
        --bsr_energy_tau "${BSR_ENERGY_TAU}" \
        --bsr_recon_ridge "${BSR_RECON_RIDGE}" \
        --bsr_band_gate 1 \
        --bsr_classifier_route energy_weighted \
        --graph_data_on_cpu "${GRAPH_DATA_ON_CPU}" \
        --cache_graph_batches "${CACHE_GRAPH_BATCHES}" \
        --save_spectral "${SAVE_SPECTRAL}" \
        2>&1 | tee "${log_file}"

    local status="${PIPESTATUS[0]}"
    if [[ "${status}" -ne 0 ]]; then
        echo "${exp}_seed_${seed} FAILED status=${status}" \
            | tee -a "${LOG_DIR}/failed.txt"
        exit "${status}"
    fi

    echo "${exp}_seed_${seed} OK" \
        | tee -a "${LOG_DIR}/finished.txt"
}

for seed in ${SEEDS}; do
    for variant in ${VARIANTS}; do
        run_one "${variant}" "${seed}"
    done
done

echo "[DONE] Logs: ${LOG_DIR}"