#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
FORCE="${FORCE:-0}"
PREFIX="${PREFIX:-fedssp_xn_tau_selected_final200_v1}"
DECISION_DIR="${DECISION_DIR:-results/fedssp_xn_tau_screen_analysis}"
EIGEN_RANK="${EIGEN_RANK:-64}"
EDGE_CHUNK_SIZE="${EDGE_CHUNK_SIZE:-65536}"

read_tau() {
  local scenario="$1"
  tr -d '[:space:]' < "${DECISION_DIR}/selected_tau_${scenario}.txt"
}

tau_tag() {
  python - "$1" <<'PY'
import sys
x = float(sys.argv[1])
print(str(int(x)) if x.is_integer() else (f"{x:g}").replace("-", "m").replace(".", "p"))
PY
}

for scenario in mix6 mix10; do
  tau="$(read_tau "${scenario}")"
  if [[ "${tau}" == "100" || "${tau}" == "100.0" ]]; then
    echo "[KEEP EXISTING] ${scenario}: selected tau=100; reuse fidelity-v2 final200 runs."
    continue
  fi

  if [[ "${scenario}" == "mix6" ]]; then
    seeds=(0 1 2 3 4)
  else
    seeds=(0 1 2)
  fi
  tag="$(tau_tag "${tau}")"

  for seed in "${seeds[@]}"; do
    exp_name="${PREFIX}_${scenario}_tau${tag}_q${EIGEN_RANK}_balanced_none_200r_seed_${seed}"
    echo "[FINAL] scenario=${scenario} tau=${tau} seed=${seed}"
    python scripts/run_fedssp_xn.py \
      --exp-name "${exp_name}" \
      --scenario "${scenario}" \
      --seed "${seed}" \
      --rounds 200 \
      --use-cuda 1 \
      --gpu "${GPU}" \
      --force "${FORCE}" \
      --hidden-dim 64 \
      --num-layers 2 \
      --heads 4 \
      --dropout 0.5 \
      --eigen-rank "${EIGEN_RANK}" \
      --edge-chunk-size "${EDGE_CHUNK_SIZE}" \
      --spectrum-mode balanced \
      --gain-activation none \
      --local-epochs 5 \
      --local-lr 0.001 \
      --weight-decay 0.0005 \
      --tau-weight "${tau}" \
      --momentum 0.5
  done
done
