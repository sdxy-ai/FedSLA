#!/usr/bin/env bash
# FedSLA-XN final-200 overnight experiment runner
#
# Completes Local and Full-Adapter experiments for Mix6/Mix10/Twitch6/WebKB3,
# optionally runs Mix6 RC, then analyzes all scenarios and builds unified CSVs.

set -u
set -o pipefail

ROOT_DIR="${ROOT_DIR:-$(pwd)}"
GPU="${GPU:-0}"
ROUNDS="${ROUNDS:-200}"
FORCE="${FORCE:-0}"
ADAPTER_RANK="${ADAPTER_RANK:-1}"
RUN_MIX6_RC="${RUN_MIX6_RC:-0}"
ALLOW_CONCURRENT="${ALLOW_CONCURRENT:-0}"
RUN_PREFLIGHT="${RUN_PREFLIGHT:-1}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${LOG_DIR:-logs/fedsla_xn_overnight_final200_${STAMP}}"
MASTER_LOG="${LOG_DIR}/master.log"
STATUS_FILE="${LOG_DIR}/job_status.tsv"

cd "${ROOT_DIR}" || {
  echo "[FATAL] Cannot enter ROOT_DIR=${ROOT_DIR}"
  exit 1
}

mkdir -p "${LOG_DIR}"
exec > >(tee -a "${MASTER_LOG}") 2>&1

echo "============================================================"
echo "FedSLA-XN overnight final-200 runner"
echo "START_TIME=$(date -Is)"
echo "ROOT_DIR=$(pwd)"
echo "GPU=${GPU}"
echo "ROUNDS=${ROUNDS}"
echo "FORCE=${FORCE}"
echo "ADAPTER_RANK=${ADAPTER_RANK}"
echo "RUN_MIX6_RC=${RUN_MIX6_RC}"
echo "RUN_PREFLIGHT=${RUN_PREFLIGHT}"
echo "LOG_DIR=${LOG_DIR}"
echo "============================================================"

if [[ ! -f scripts/run_fedsla_xn_matrix.sh ]]; then
  echo "[FATAL] Missing scripts/run_fedsla_xn_matrix.sh"
  exit 2
fi

if [[ ! -f scripts/analyze_fedsla_xn_final.py ]]; then
  echo "[FATAL] Missing scripts/analyze_fedsla_xn_final.py"
  exit 2
fi

if ! command -v python >/dev/null 2>&1; then
  echo "[FATAL] python is not available in PATH"
  exit 2
fi

if [[ "${ALLOW_CONCURRENT}" != "1" ]]; then
  EXISTING="$(
    pgrep -af 'scripts/run_fedsla_xn.py' \
      | grep -v 'run_fedsla_xn_overnight_final200.sh' \
      || true
  )"
  if [[ -n "${EXISTING}" ]]; then
    echo "[FATAL] Existing FedSLA-XN process detected:"
    echo "${EXISTING}"
    echo "Stop it first, or set ALLOW_CONCURRENT=1 deliberately."
    exit 3
  fi
fi

echo
echo "=== ENVIRONMENT ==="
python --version
git rev-parse --abbrev-ref HEAD 2>/dev/null || true
git rev-parse HEAD 2>/dev/null || true
git status --short 2>/dev/null || true
nvidia-smi --query-gpu=index,name,memory.total,memory.free \
  --format=csv,noheader 2>/dev/null || true
df -h . | tail -n 1 || true

printf "job\tstatus\tstart_time\tend_time\n" > "${STATUS_FILE}"
declare -a FAILED_JOBS=()

record_status() {
  local job="$1"
  local status="$2"
  local start_time="$3"
  local end_time="$4"
  printf "%s\t%s\t%s\t%s\n" \
    "${job}" "${status}" "${start_time}" "${end_time}" \
    >> "${STATUS_FILE}"
}

expected_clients() {
  case "$1" in
    mix6) echo 6 ;;
    mix10) echo 10 ;;
    twitch6) echo 6 ;;
    webkb3) echo 3 ;;
    *)
      echo "[FATAL] Unknown scenario: $1" >&2
      return 1
      ;;
  esac
}

cleanup_incomplete_runs() {
  local prefix="$1"
  local scenario="$2"
  local methods="$3"
  local seeds="$4"
  local expected
  expected="$(expected_clients "${scenario}")" || return 1

  echo
  echo "=== CLEANUP INCOMPLETE: ${prefix} ${scenario} ==="

  PREFIX_ARG="${prefix}" \
  SCENARIO_ARG="${scenario}" \
  METHODS_ARG="${methods}" \
  SEEDS_ARG="${seeds}" \
  ROUNDS_ARG="${ROUNDS}" \
  EXPECTED_CLIENTS_ARG="${expected}" \
  python - <<'PY'
from pathlib import Path
import os
import shutil
import pandas as pd

root = Path("results")
prefix = os.environ["PREFIX_ARG"]
scenario = os.environ["SCENARIO_ARG"]
methods = os.environ["METHODS_ARG"].split()
seeds = [int(x) for x in os.environ["SEEDS_ARG"].split()]
rounds = int(os.environ["ROUNDS_ARG"])
expected_clients = int(os.environ["EXPECTED_CLIENTS_ARG"])

for method in methods:
    for seed in seeds:
        directory = root / (
            f"{prefix}_{scenario}_{method}_{rounds}r_seed_{seed}"
        )

        if not directory.exists():
            print("[NOT STARTED]", directory)
            continue

        metrics_path = directory / "metrics.csv"
        clients_path = directory / "client_metrics.csv"
        complete = False
        reason = ""

        try:
            if not metrics_path.is_file():
                reason = "missing metrics.csv"
            elif not clients_path.is_file():
                reason = "missing client_metrics.csv"
            else:
                metrics = pd.read_csv(metrics_path)
                clients = pd.read_csv(clients_path)
                max_round = int(metrics["round"].max())
                round_count = int(metrics["round"].nunique())
                client_count = int(clients["client_id"].nunique())
                complete = (
                    max_round == rounds - 1
                    and round_count == rounds
                    and client_count == expected_clients
                )
                reason = (
                    f"max_round={max_round}, round_count={round_count}, "
                    f"client_count={client_count}"
                )
        except Exception as error:
            reason = f"read error: {error!r}"

        if complete:
            print("[KEEP COMPLETE]", directory, reason)
        else:
            print("[REMOVE INCOMPLETE]", directory, reason)
            shutil.rmtree(directory)
PY
}

run_matrix_job() {
  local job_name="$1"
  local scenario="$2"
  local methods="$3"
  local seeds="$4"
  local prefix="$5"
  local start_time end_time rc

  start_time="$(date -Is)"
  echo
  echo "============================================================"
  echo "JOB=${job_name}"
  echo "SCENARIO=${scenario}"
  echo "METHODS=${methods}"
  echo "SEEDS=${seeds}"
  echo "PREFIX=${prefix}"
  echo "START=${start_time}"
  echo "============================================================"

  cleanup_incomplete_runs \
    "${prefix}" "${scenario}" "${methods}" "${seeds}"

  if GPU="${GPU}" \
     SCENARIOS="${scenario}" \
     METHODS="${methods}" \
     SEEDS="${seeds}" \
     ROUNDS="${ROUNDS}" \
     PREFIX="${prefix}" \
     ADAPTER_RANK="${ADAPTER_RANK}" \
     FORCE="${FORCE}" \
     bash scripts/run_fedsla_xn_matrix.sh
  then
    end_time="$(date -Is)"
    echo "[PASS] ${job_name} END=${end_time}"
    record_status "${job_name}" "PASS" "${start_time}" "${end_time}"
  else
    rc=$?
    end_time="$(date -Is)"
    echo "[FAIL] ${job_name} rc=${rc} END=${end_time}"
    record_status "${job_name}" "FAIL(${rc})" "${start_time}" "${end_time}"
    FAILED_JOBS+=("${job_name}")
  fi
}

run_preflight() {
  echo
  echo "=== DATA PREFLIGHT ==="

  python - <<'PY'
from openfgl.flcore.fedsla_xn.data import build_scenario_clients

specs = [
    ("mix6", 6),
    ("mix10", 10),
    ("twitch6", 6),
    ("webkb3", 3),
]

for scenario, expected_clients in specs:
    clients = build_scenario_clients(
        scenario,
        data_root="./data/fedsla_xn",
        seed=0,
        train_ratio=0.30,
        calibration_ratio=0.10,
        val_ratio=0.20,
        test_ratio=0.40,
    )
    if len(clients) != expected_clients:
        raise RuntimeError(
            f"{scenario}: expected {expected_clients} clients, got {len(clients)}"
        )
    print(f"\n[{scenario}] clients={len(clients)}")
    for client in clients:
        print({
            "client_id": client.client_id,
            "dataset": client.dataset_name,
            "nodes": int(client.data.num_nodes),
            "edges": int(client.data.edge_index.size(1)),
            "features": int(client.num_features),
            "classes": int(client.num_classes),
        })

print("\nALL_SCENARIO_PREFLIGHT_PASS")
PY
}

analyze_scenario() {
  local scenario="$1"
  local output_dir="$2"
  shift 2
  local patterns=("$@")
  local rc

  echo
  echo "============================================================"
  echo "ANALYZE=${scenario}"
  echo "OUTPUT=${output_dir}"
  echo "============================================================"

  rm -rf "${output_dir}"

  if python scripts/analyze_fedsla_xn_final.py \
      "${patterns[@]}" \
      --output-dir "${output_dir}"
  then
    echo "[ANALYSIS PASS] ${scenario}"
    for file in \
      xn_final_method_summary.csv \
      xn_final_endpoint_comparisons.csv \
      xn_final_adapter_effects.csv
    do
      if [[ -f "${output_dir}/${file}" ]]; then
        echo
        echo "--- ${output_dir}/${file} ---"
        cat "${output_dir}/${file}"
      fi
    done
  else
    rc=$?
    echo "[ANALYSIS FAIL] ${scenario} rc=${rc}"
    FAILED_JOBS+=("analysis_${scenario}")
  fi
}

run_webkb_horizon_audit() {
  local output_dir="results/xn_core200_webkb3_complete_analysis"
  mkdir -p "${output_dir}"
  echo
  echo "=== WEBKB3 HORIZON AUDIT ==="

  python - <<'PY'
from pathlib import Path
import numpy as np
import pandas as pd

root = Path("results")
rows = []

for method in ["shared", "always"]:
    for seed in [0, 1, 2, 3, 4]:
        directory = root / (
            "xn_rank1_external200_q1_v1_"
            f"webkb3_{method}_200r_seed_{seed}"
        )
        metrics_path = directory / "metrics.csv"
        if not metrics_path.is_file():
            print("[SKIP MISSING]", metrics_path)
            continue

        frame = pd.read_csv(metrics_path).sort_values("round")
        value_column = "mean_val_macro_f1"
        best_index = frame[value_column].astype(float).idxmax()
        best_round = int(frame.loc[best_index, "round"])
        tail = frame.tail(40)
        before_tail = frame.iloc[:-40]
        x = tail["round"].to_numpy(dtype=float)
        y = tail[value_column].to_numpy(dtype=float)
        tail_slope = float(np.polyfit(x, y, 1)[0])
        best_before_tail = float(before_tail[value_column].max())
        best_in_tail = float(tail[value_column].max())
        tail_gain = best_in_tail - best_before_tail
        genuine_late_signal = bool(
            best_round >= 160
            and tail_slope > 1e-4
            and tail_gain >= 0.002
        )
        rows.append({
            "method": method,
            "seed": seed,
            "best_round": best_round,
            "best_val_macro_f1": float(frame.loc[best_index, value_column]),
            "tail_slope": tail_slope,
            "best_before_tail": best_before_tail,
            "best_in_tail": best_in_tail,
            "tail_gain": tail_gain,
            "genuine_late_signal": int(genuine_late_signal),
        })

result = pd.DataFrame(rows)
if result.empty:
    raise SystemExit("WEBKB3_HORIZON_AUDIT_NO_ROWS")

print(result.sort_values(["method", "seed"]).to_string(index=False))
summary = (
    result.groupby("method")
    .agg(
        seed_count=("seed", "count"),
        mean_best_round=("best_round", "mean"),
        late_signal_count=("genuine_late_signal", "sum"),
        mean_tail_slope=("tail_slope", "mean"),
        mean_tail_gain=("tail_gain", "mean"),
    )
)
print("\n=== WEBKB3 HORIZON SUMMARY ===")
print(summary.to_string())
need_300 = bool((summary["late_signal_count"] >= 3).any())
decision = (
    "RUN_WEBKB3_300_CORE_DIAGNOSTIC"
    if need_300
    else "FREEZE_WEBKB3_AS_TRUE_FAILURE"
)
print("\nDECISION:", decision)
output = Path(
    "results/xn_core200_webkb3_complete_analysis/"
    "xn_webkb3_horizon_audit.csv"
)
result.to_csv(output, index=False)
print("Saved:", output)
PY
}

build_unified_summary() {
  echo
  echo "=== BUILD UNIFIED CORE-200 SUMMARY ==="

  python - <<'PY'
from pathlib import Path
import pandas as pd

root = Path("results")
analysis_dirs = {
    "mix6": root / "xn_core200_mix6_complete_analysis",
    "mix10": root / "xn_core200_mix10_complete_analysis",
    "twitch6": root / "xn_core200_twitch6_complete_analysis",
    "webkb3": root / "xn_core200_webkb3_complete_analysis",
}
output_dir = root / "xn_core200_all_scenarios_summary"
output_dir.mkdir(parents=True, exist_ok=True)
method_frames = []
endpoint_frames = []
adapter_frames = []

for scenario, directory in analysis_dirs.items():
    method_path = directory / "xn_final_method_summary.csv"
    endpoint_path = directory / "xn_final_endpoint_comparisons.csv"
    adapter_path = directory / "xn_final_adapter_effects.csv"

    if method_path.is_file():
        frame = pd.read_csv(method_path)
        frame.insert(0, "analysis_scenario", scenario)
        method_frames.append(frame)
    if endpoint_path.is_file():
        frame = pd.read_csv(endpoint_path)
        frame.insert(0, "analysis_scenario", scenario)
        endpoint_frames.append(frame)
    if adapter_path.is_file():
        frame = pd.read_csv(adapter_path)
        frame.insert(0, "analysis_scenario", scenario)
        adapter_frames.append(frame)

if method_frames:
    methods = pd.concat(method_frames, ignore_index=True)
    methods.to_csv(output_dir / "xn_all_method_summary.csv", index=False)
    print("\n=== ALL METHOD SUMMARY ===")
    print(methods.to_string(index=False))
if endpoint_frames:
    endpoints = pd.concat(endpoint_frames, ignore_index=True)
    endpoints.to_csv(output_dir / "xn_all_endpoint_comparisons.csv", index=False)
    print("\n=== ALL ENDPOINT COMPARISONS ===")
    print(endpoints.to_string(index=False))
if adapter_frames:
    adapters = pd.concat(adapter_frames, ignore_index=True)
    adapters.to_csv(output_dir / "xn_all_adapter_effects.csv", index=False)
    print("\n=== ALL ADAPTER EFFECTS ===")
    print(adapters.to_string(index=False))

print("\nSaved to:", output_dir)
PY
}

if [[ "${RUN_PREFLIGHT}" == "1" ]]; then
  if ! run_preflight; then
    echo "[FATAL] Dataset preflight failed. No experiment was started."
    exit 4
  fi
fi

# Core missing experiments. Complete outputs are preserved on resume.
run_matrix_job \
  "mix6_local_full_adapter" \
  "mix6" \
  "local oracle" \
  "0 1 2 3 4" \
  "xn_final200_full_v1"

run_matrix_job \
  "mix10_local_full_adapter" \
  "mix10" \
  "local oracle" \
  "0 1 2" \
  "xn_external200_full_v1"

run_matrix_job \
  "twitch6_local_full_adapter" \
  "twitch6" \
  "local oracle" \
  "0 1 2" \
  "xn_external200_full_v1"

run_matrix_job \
  "webkb3_local_full_adapter" \
  "webkb3" \
  "local oracle" \
  "0 1 2 3 4" \
  "xn_external200_full_v1"

if [[ "${RUN_MIX6_RC}" == "1" ]]; then
  run_matrix_job \
    "mix6_rc_optional" \
    "mix6" \
    "rc" \
    "0 1 2 3 4" \
    "xn_final200_rc_v1"
fi

MIX6_PATTERNS=(
  'results/xn_final200_full_v1_mix6_local_*'
  'results/xn_rank1_final200_v1_mix6_shared_*'
  'results/xn_rank1_final200_v1_mix6_always_*'
  'results/xn_final200_full_v1_mix6_oracle_*'
)
if [[ "${RUN_MIX6_RC}" == "1" ]]; then
  MIX6_PATTERNS+=(
    'results/xn_final200_rc_v1_mix6_rc_*'
  )
fi

analyze_scenario \
  "mix6" \
  "results/xn_core200_mix6_complete_analysis" \
  "${MIX6_PATTERNS[@]}"

analyze_scenario \
  "mix10" \
  "results/xn_core200_mix10_complete_analysis" \
  'results/xn_external200_full_v1_mix10_local_*' \
  'results/xn_rank1_horizon200_v1_mix10_shared_*' \
  'results/xn_rank1_horizon200_v1_mix10_always_*' \
  'results/xn_external200_full_v1_mix10_oracle_*'

analyze_scenario \
  "twitch6" \
  "results/xn_core200_twitch6_complete_analysis" \
  'results/xn_external200_full_v1_twitch6_local_*' \
  'results/xn_rank1_external200_q1_v1_twitch6_shared_*' \
  'results/xn_rank1_external200_q1_v1_twitch6_always_*' \
  'results/xn_external200_full_v1_twitch6_oracle_*'

analyze_scenario \
  "webkb3" \
  "results/xn_core200_webkb3_complete_analysis" \
  'results/xn_external200_full_v1_webkb3_local_*' \
  'results/xn_rank1_external200_q1_v1_webkb3_shared_*' \
  'results/xn_rank1_external200_q1_v1_webkb3_always_*' \
  'results/xn_external200_full_v1_webkb3_oracle_*'

run_webkb_horizon_audit
build_unified_summary

echo
echo "============================================================"
echo "OVERNIGHT RUN FINISHED"
echo "END_TIME=$(date -Is)"
echo "STATUS_FILE=${STATUS_FILE}"
echo "MASTER_LOG=${MASTER_LOG}"
echo "============================================================"
cat "${STATUS_FILE}"

if (( ${#FAILED_JOBS[@]} > 0 )); then
  echo
  echo "[WARNING] Failed jobs:"
  printf '  - %s\n' "${FAILED_JOBS[@]}"
  echo "Re-run the same command after fixing the error."
  exit 10
fi

echo
echo "ALL_REQUESTED_EXPERIMENTS_AND_ANALYSES_PASS"
