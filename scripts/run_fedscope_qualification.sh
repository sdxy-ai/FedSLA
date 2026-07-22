#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
SCENARIO="${SCENARIO:-mix6}"
SEEDS="${SEEDS:-0 1 2}"
ROUNDS="${ROUNDS:-30}"
FORCE="${FORCE:-0}"
PREFIX="${PREFIX:-fedscope_q1}"
PROBE_EVERY="${PROBE_EVERY:-2}"
PROBE_BANDS="${PROBE_BANDS:-8}"
PROBE_DEGREE="${PROBE_DEGREE:-12}"
STRUCTURE_PROBES="${STRUCTURE_PROBES:-8}"

for seed in ${SEEDS}; do
  for method in local shared oracle; do
    exp_name="${PREFIX}_${SCENARIO}_${method}_${ROUNDS}r_seed_${seed}"
    output_dir="results/${exp_name}"

    if [[ -d "${output_dir}" && "${FORCE}" != "1" ]]; then
      metric_rows=0
      client_rows=0
      [[ -f "${output_dir}/metrics.csv" ]] && metric_rows="$(python - "${output_dir}/metrics.csv" <<'PY'
import pandas as pd, sys
print(len(pd.read_csv(sys.argv[1])))
PY
)"
      [[ -f "${output_dir}/client_metrics.csv" ]] && client_rows="$(python - "${output_dir}/client_metrics.csv" <<'PY'
import pandas as pd, sys
print(len(pd.read_csv(sys.argv[1])))
PY
)"
      probe_ok=1
      [[ "${method}" == "oracle" && ! -f "${output_dir}/fedscope_probe.csv" ]] && probe_ok=0
      if [[ "${metric_rows}" -ge "${ROUNDS}" && "${client_rows}" -ge "$((ROUNDS * 6))" && "${probe_ok}" -eq 1 ]]; then
        echo "[SKIP COMPLETE] ${exp_name}"
        continue
      fi
      echo "[ERROR] Incomplete existing output: ${output_dir}"
      echo "Use FORCE=1 to replace it."
      exit 1
    fi

    probe=0
    [[ "${method}" == "oracle" ]] && probe=1

    python scripts/run_fedsla_xn.py \
      --exp-name "${exp_name}" \
      --result-root ./results \
      --data-root ./data/fedsla_xn \
      --scenario "${SCENARIO}" \
      --method "${method}" \
      --seed "${seed}" \
      --rounds "${ROUNDS}" \
      --use-cuda 1 \
      --gpu "${GPU}" \
      --force 1 \
      --hidden-dim 64 \
      --num-layers 2 \
      --order-count 5 \
      --dropout 0.5 \
      --local-epochs 5 \
      --local-lr 0.01 \
      --weight-decay 0.0005 \
      --adapter-rank 4 \
      --adapter-epochs 2 \
      --adapter-lr 0.01 \
      --adapter-weight-decay 0.0001 \
      --adapter-train-gamma 1.0 \
      --gamma-candidates "0,0.25,0.5,0.75,1.0" \
      --rank-candidates "0,1,2,4" \
      --train-ratio 0.30 \
      --calibration-ratio 0.10 \
      --val-ratio 0.20 \
      --test-ratio 0.40 \
      --fedscope-probe "${probe}" \
      --fedscope-every "${PROBE_EVERY}" \
      --fedscope-bands "${PROBE_BANDS}" \
      --fedscope-degree "${PROBE_DEGREE}" \
      --fedscope-structure-probes "${STRUCTURE_PROBES}"
  done
done

echo "[DONE] FedSCOPE qualification runs"
