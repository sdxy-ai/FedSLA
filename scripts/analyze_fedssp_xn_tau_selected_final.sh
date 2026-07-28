#!/usr/bin/env bash
set -euo pipefail

DECISION_DIR="${DECISION_DIR:-results/fedssp_xn_tau_screen_analysis}"
SELECTED_PREFIX="${SELECTED_PREFIX:-fedssp_xn_tau_selected_final200_v1}"
OUTPUT_DIR="${OUTPUT_DIR:-results/fedssp_xn_tau_selected_final_analysis}"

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

mix6_tau="$(read_tau mix6)"
mix10_tau="$(read_tau mix10)"

if [[ "${mix6_tau}" == "100" || "${mix6_tau}" == "100.0" ]]; then
  mix6_pattern='results/fedssp_xn_fidelity_v2_final200_mix6_q64_balanced_none_200r_seed_*'
else
  mix6_pattern="results/${SELECTED_PREFIX}_mix6_tau$(tau_tag "${mix6_tau}")_q64_balanced_none_200r_seed_*"
fi

if [[ "${mix10_tau}" == "100" || "${mix10_tau}" == "100.0" ]]; then
  mix10_pattern='results/fedssp_xn_fidelity_v2_final200_mix10_q64_balanced_none_200r_seed_*'
else
  mix10_pattern="results/${SELECTED_PREFIX}_mix10_tau$(tau_tag "${mix10_tau}")_q64_balanced_none_200r_seed_*"
fi

echo "mix6 FedSSP pattern: ${mix6_pattern}"
echo "mix10 FedSSP pattern: ${mix10_pattern}"

python scripts/analyze_fedssp_xn_final.py \
  --fedssp \
  "${mix6_pattern}" \
  "${mix10_pattern}" \
  --fedsla \
  'results/fedsla_prox_final200_v1_mix6_mu10_200r_seed_*' \
  'results/fedsla_prox_final200_v1_mix10_mu0p1_200r_seed_*' \
  --bootstrap-samples 20000 \
  --bootstrap-seed 20260727 \
  --output-dir "${OUTPUT_DIR}"

python scripts/analyze_fedssp_xn_fidelity.py \
  "${mix6_pattern}" \
  "${mix10_pattern}" \
  --output-dir "${OUTPUT_DIR}/fidelity_diagnostics"
