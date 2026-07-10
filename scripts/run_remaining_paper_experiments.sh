#!/usr/bin/env bash
# -*- coding: utf-8 -*-

# ============================================================
# Run remaining experiments for FedSLA-SUPA paper
#
# Usage:
#   bash scripts/run_remaining_paper_experiments.sh
#
# Recommended overnight:
#   nohup bash scripts/run_remaining_paper_experiments.sh > overnight_remaining.log 2>&1 &
#
# Optional:
#   GPU=1 bash scripts/run_remaining_paper_experiments.sh
#   FORCE=1 bash scripts/run_remaining_paper_experiments.sh
#   RUN_LOCAL=1 bash scripts/run_remaining_paper_experiments.sh
#   RUN_ABLATION=1 bash scripts/run_remaining_paper_experiments.sh
#   RUN_TOPO_CLASSICAL=0 bash scripts/run_remaining_paper_experiments.sh
# ============================================================

set -uo pipefail

GPU="${GPU:-0}"
USE_CUDA="${USE_CUDA:-1}"
SEEDS="${SEEDS:-0 1 2}"
RESULTS_DIR="${RESULTS_DIR:-results}"
FORCE="${FORCE:-0}"

# 默认跑传统基线
RUN_BPN_CLASSICAL="${RUN_BPN_CLASSICAL:-1}"
RUN_TOPO_CLASSICAL="${RUN_TOPO_CLASSICAL:-1}"

# Local 算法不确定你的 run_exp.py 是否支持，默认关闭
RUN_LOCAL="${RUN_LOCAL:-0}"

# Adapter/Gate 消融补 seed，默认关闭
RUN_ABLATION="${RUN_ABLATION:-0}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="logs/remaining_paper_${TIMESTAMP}"
mkdir -p "${LOG_DIR}"

FINISHED_LIST="${LOG_DIR}/finished.txt"
FAILED_LIST="${LOG_DIR}/failed.txt"
touch "${FINISHED_LIST}" "${FAILED_LIST}"

echo "============================================================"
echo "FedSLA-SUPA remaining paper experiments"
echo "Start time          : $(date)"
echo "GPU                 : ${GPU}"
echo "USE_CUDA            : ${USE_CUDA}"
echo "SEEDS               : ${SEEDS}"
echo "RESULTS_DIR         : ${RESULTS_DIR}"
echo "FORCE               : ${FORCE}"
echo "RUN_BPN_CLASSICAL   : ${RUN_BPN_CLASSICAL}"
echo "RUN_TOPO_CLASSICAL  : ${RUN_TOPO_CLASSICAL}"
echo "RUN_LOCAL           : ${RUN_LOCAL}"
echo "RUN_ABLATION        : ${RUN_ABLATION}"
echo "LOG_DIR             : ${LOG_DIR}"
echo "============================================================"


run_one () {
  local EXP="$1"
  local SEED="$2"
  shift 2

  local OUT_DIR="${RESULTS_DIR}/${EXP}_seed_${SEED}"
  local METRICS="${OUT_DIR}/metrics.csv"
  local LOG_FILE="${LOG_DIR}/${EXP}_seed_${SEED}.log"

  echo ""
  echo "------------------------------------------------------------"
  echo "[START] ${EXP} | seed=${SEED}"
  echo "Output: ${OUT_DIR}"
  echo "Log   : ${LOG_FILE}"
  echo "------------------------------------------------------------"

  if [[ "${FORCE}" != "1" && -f "${METRICS}" ]]; then
    echo "[SKIP] metrics exists: ${METRICS}"
    echo "${EXP}_seed_${SEED} SKIPPED" >> "${FINISHED_LIST}"
    return 0
  fi

  python run_exp.py \
    --exp "${EXP}" \
    --seed "${SEED}" \
    --use_cuda "${USE_CUDA}" \
    --gpuid "${GPU}" \
    "$@" 2>&1 | tee "${LOG_FILE}"

  local STATUS="${PIPESTATUS[0]}"

  if [[ "${STATUS}" -eq 0 ]]; then
    echo "[OK] ${EXP} | seed=${SEED}"
    echo "${EXP}_seed_${SEED} OK" >> "${FINISHED_LIST}"
  else
    echo "[FAILED] ${EXP} | seed=${SEED} | status=${STATUS}"
    echo "${EXP}_seed_${SEED} FAILED status=${STATUS}" >> "${FAILED_LIST}"
  fi

  return 0
}


# ============================================================
# Part 1. BPN classical baselines
# ============================================================

if [[ "${RUN_BPN_CLASSICAL}" == "1" ]]; then
  echo ""
  echo "============================================================"
  echo "Part 1: BPN classical baselines"
  echo "============================================================"

  for seed in ${SEEDS}; do
    run_one "fair_bpn_fedavg_gin_seed${seed}" "${seed}" \
      --scenario graph_fl \
      --task graph_cls \
      --dataset BZR,PROTEINS,NCI1 \
      --simulation graph_fl_cross_domain \
      --clients 3 \
      --algorithm fedavg \
      --model gin \
      --rounds 100 \
      --hid_dim 64 \
      --num_layers 2 \
      --dropout 0.5 \
      --batch_size 32 \
      --local_lr 0.001 \
      --global_epochs 5 \
      --agg_weight sample
  done

  for seed in ${SEEDS}; do
    run_one "fair_bpn_fedprox_gin_mu1e3_seed${seed}" "${seed}" \
      --scenario graph_fl \
      --task graph_cls \
      --dataset BZR,PROTEINS,NCI1 \
      --simulation graph_fl_cross_domain \
      --clients 3 \
      --algorithm fedprox \
      --model gin \
      --rounds 100 \
      --hid_dim 64 \
      --num_layers 2 \
      --dropout 0.5 \
      --batch_size 32 \
      --local_lr 0.001 \
      --global_epochs 5 \
      --fedprox_mu 0.001 \
      --agg_weight sample
  done

  if [[ "${RUN_LOCAL}" == "1" ]]; then
    for seed in ${SEEDS}; do
      run_one "fair_bpn_local_gin_seed${seed}" "${seed}" \
        --scenario graph_fl \
        --task graph_cls \
        --dataset BZR,PROTEINS,NCI1 \
        --simulation graph_fl_cross_domain \
        --clients 3 \
        --algorithm local \
        --model gin \
        --rounds 100 \
        --hid_dim 64 \
        --num_layers 2 \
        --dropout 0.5 \
        --batch_size 32 \
        --local_lr 0.001 \
        --global_epochs 5
    done
  else
    echo "[INFO] Skip BPN Local-GIN. Set RUN_LOCAL=1 if --algorithm local is supported."
  fi
fi


# ============================================================
# Part 2. PROTEINS topology classical baselines
# ============================================================

if [[ "${RUN_TOPO_CLASSICAL}" == "1" ]]; then
  echo ""
  echo "============================================================"
  echo "Part 2: PROTEINS topology classical baselines"
  echo "============================================================"

  for seed in ${SEEDS}; do
    run_one "fair_topo_proteins5_fedavg_gin_seed${seed}" "${seed}" \
      --scenario graph_fl \
      --task graph_cls \
      --dataset PROTEINS \
      --simulation graph_fl_topology_skew \
      --clients 5 \
      --algorithm fedavg \
      --model gin \
      --rounds 100 \
      --hid_dim 64 \
      --num_layers 2 \
      --dropout 0.5 \
      --batch_size 32 \
      --local_lr 0.001 \
      --global_epochs 5 \
      --agg_weight sample
  done

  for seed in ${SEEDS}; do
    run_one "fair_topo_proteins5_fedprox_gin_mu1e3_seed${seed}" "${seed}" \
      --scenario graph_fl \
      --task graph_cls \
      --dataset PROTEINS \
      --simulation graph_fl_topology_skew \
      --clients 5 \
      --algorithm fedprox \
      --model gin \
      --rounds 100 \
      --hid_dim 64 \
      --num_layers 2 \
      --dropout 0.5 \
      --batch_size 32 \
      --local_lr 0.001 \
      --global_epochs 5 \
      --fedprox_mu 0.001 \
      --agg_weight sample
  done

  echo ""
  echo "============================================================"
  echo "Part 3: NCI1 topology classical baselines"
  echo "============================================================"

  for seed in ${SEEDS}; do
    run_one "fair_topo_nci15_fedavg_gin_seed${seed}" "${seed}" \
      --scenario graph_fl \
      --task graph_cls \
      --dataset NCI1 \
      --simulation graph_fl_topology_skew \
      --clients 5 \
      --algorithm fedavg \
      --model gin \
      --rounds 100 \
      --hid_dim 64 \
      --num_layers 2 \
      --dropout 0.5 \
      --batch_size 32 \
      --local_lr 0.001 \
      --global_epochs 5 \
      --agg_weight sample
  done

  for seed in ${SEEDS}; do
    run_one "fair_topo_nci15_fedprox_gin_mu1e3_seed${seed}" "${seed}" \
      --scenario graph_fl \
      --task graph_cls \
      --dataset NCI1 \
      --simulation graph_fl_topology_skew \
      --clients 5 \
      --algorithm fedprox \
      --model gin \
      --rounds 100 \
      --hid_dim 64 \
      --num_layers 2 \
      --dropout 0.5 \
      --batch_size 32 \
      --local_lr 0.001 \
      --global_epochs 5 \
      --fedprox_mu 0.001 \
      --agg_weight sample
  done
fi


# ============================================================
# Part 4. Optional ablation seed completion
# ============================================================

if [[ "${RUN_ABLATION}" == "1" ]]; then
  echo ""
  echo "============================================================"
  echo "Part 4: Optional ablation completion"
  echo "============================================================"

  # Fixed Adapter, alpha=1, r=1, K=7
  for seed in ${SEEDS}; do
    run_one "fair_bpn_fedsla_fixed_k7_r1_seed${seed}" "${seed}" \
      --scenario graph_fl \
      --task graph_cls \
      --dataset BZR,PROTEINS,NCI1 \
      --simulation graph_fl_cross_domain \
      --clients 3 \
      --algorithm fedsla \
      --model fedsla_cheb \
      --rounds 100 \
      --hid_dim 64 \
      --num_layers 2 \
      --dropout 0.5 \
      --batch_size 32 \
      --local_lr 0.001 \
      --cheb_k 7 \
      --rank 1 \
      --adapter_alpha 1.0 \
      --adapter_reg 0.0001 \
      --global_epochs 5 \
      --adapter_epochs 1 \
      --safe_adapter 0 \
      --agg_weight sample
  done

  # Gate Adapter, warmup=5
  for seed in ${SEEDS}; do
    run_one "fair_bpn_fedsla_gate_k7_r1_warm5_seed${seed}" "${seed}" \
      --scenario graph_fl \
      --task graph_cls \
      --dataset BZR,PROTEINS,NCI1 \
      --simulation graph_fl_cross_domain \
      --clients 3 \
      --algorithm fedsla \
      --model fedsla_cheb \
      --rounds 100 \
      --hid_dim 64 \
      --num_layers 2 \
      --dropout 0.5 \
      --batch_size 32 \
      --local_lr 0.001 \
      --cheb_k 7 \
      --rank 1 \
      --adapter_alpha 1.0 \
      --adapter_reg 0.0001 \
      --global_epochs 5 \
      --adapter_epochs 1 \
      --safe_adapter 1 \
      --adapter_warmup_rounds 5 \
      --adapter_scale_candidates 0,0.1,0.25,0.5,1.0 \
      --adapter_gate_metric accuracy \
      --agg_weight sample
  done
fi


# ============================================================
# Part 5. Summaries
# ============================================================

echo ""
echo "============================================================"
echo "Part 5: Generate summary tables"
echo "============================================================"

SUMMARY_DIR="${LOG_DIR}/summaries"
mkdir -p "${SUMMARY_DIR}"

if [[ -f "scripts/make_paper_tables.py" ]]; then
  python scripts/make_paper_tables.py \
    --root results \
    --out_dir "${SUMMARY_DIR}" \
    2>&1 | tee "${SUMMARY_DIR}/make_paper_tables.log"
else
  echo "[INFO] scripts/make_paper_tables.py not found. Skip."
fi

echo ""
echo "[Quick summary] BPN"
python scripts/compare_fedsla_gate_results.py \
  --root results \
  --contains \
  fair_bpn_local_gin \
  fair_bpn_fedavg_gin \
  fair_bpn_fedprox_gin \
  fair_bpn_global_cheb_k7 \
  fair_bpn_fedsla_alpha0_k7_r1 \
  fair_bpn_fedsla_supa_v2_center_adapt_beta01_tau05 \
  2>&1 | tee "${SUMMARY_DIR}/quick_bpn.txt"

echo ""
echo "[Quick summary] PROTEINS topology"
python scripts/compare_fedsla_gate_results.py \
  --root results \
  --contains \
  fair_topo_proteins5_fedavg_gin \
  fair_topo_proteins5_fedprox_gin \
  fair_topo_proteins5_global_cheb_k7 \
  fair_topo_proteins5_fedsla_alpha0_k7_r1 \
  fair_topo_proteins5_fedsla_supa_v2_center_adapt_beta01_tau05 \
  2>&1 | tee "${SUMMARY_DIR}/quick_topo_proteins5.txt"

echo ""
echo "[Quick summary] NCI1 topology"
python scripts/compare_fedsla_gate_results.py \
  --root results \
  --contains \
  fair_topo_nci15_fedavg_gin \
  fair_topo_nci15_fedprox_gin \
  fair_topo_nci15_global_cheb_k7 \
  fair_topo_nci15_fedsla_alpha0_k7_r1 \
  fair_topo_nci15_fedsla_supa_v2_center_adapt_beta01_tau05 \
  2>&1 | tee "${SUMMARY_DIR}/quick_topo_nci15.txt"

echo ""
echo "============================================================"
echo "All experiments finished."
echo "End time      : $(date)"
echo "Log dir       : ${LOG_DIR}"
echo "Finished list : ${FINISHED_LIST}"
echo "Failed list   : ${FAILED_LIST}"
echo "============================================================"

echo ""
echo "Failed experiments:"
cat "${FAILED_LIST}" || true