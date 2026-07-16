#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "$0")/.."

DATASETS="${DATASETS:-PROTEINS NCI1 DD}"
SEEDS="${SEEDS:-0 1 2}"
ROUNDS="${ROUNDS:-30}"
CLIENTS="${CLIENTS:-10}"
METHODS="${METHODS:-soft soft_ema_anchor}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"

status=0

for dataset in ${DATASETS}; do
    dataset_lower="$(printf '%s' "${dataset}" | tr '[:upper:]' '[:lower:]')"

    for method in ${METHODS}; do
        case "${method}" in
            soft)
                prefix="topo10_fedsla_v21_soft_30r"
                ;;
            soft_ema_anchor)
                prefix="topo10_fedsla_v21_soft_ema_anchor_30r"
                ;;
            *)
                echo "[FAIL] Unsupported method=${method}"
                exit 2
                ;;
        esac

        for seed in ${SEEDS}; do
            directory="results/${prefix}_${dataset_lower}_hytg_sp_gin_soft_v21_${ROUNDS}r_seed_${seed}"

            if "${PYTHON_BIN}" - "${directory}" "${ROUNDS}" "${CLIENTS}" <<'PY'
import json
import math
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1])
rounds = int(sys.argv[2])
clients = int(sys.argv[3])

metrics_path = root / "metrics.csv"
client_path = root / "client_metrics.csv"
audit_path = root / "soft_gate_audit.jsonl"

for path in (metrics_path, client_path, audit_path):
    if not path.is_file():
        raise SystemExit(1)

metrics = pd.read_csv(metrics_path)
client = pd.read_csv(client_path)

round_col = next(
    (name for name in ("current_round", "curr_round", "round") if name in metrics.columns),
    None,
)
client_round_col = next(
    (name for name in ("current_round", "curr_round", "round") if name in client.columns),
    None,
)
client_id_col = next(
    (name for name in ("client_id", "client", "client_idx", "cid") if name in client.columns),
    None,
)

if round_col is None or client_round_col is None or client_id_col is None:
    raise SystemExit(1)

records = [
    json.loads(line)
    for line in audit_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
records = [
    item
    for item in records
    if 0 <= int(item["round"]) < rounds
]
pairs = {
    (int(item["round"]), int(item["client_id"]))
    for item in records
}

if metrics[round_col].nunique() < rounds:
    raise SystemExit(1)
if client[client_round_col].nunique() < rounds:
    raise SystemExit(1)
if client[client_id_col].nunique() != clients:
    raise SystemExit(1)
if len(pairs) != rounds * clients:
    raise SystemExit(1)

for item in records:
    gamma = float(item["selected_gamma"])
    cap = float(item["gamma_cap"])
    score = float(item["soft_score"])
    anchor = float(item["anchor_penalty_mean"])
    if not all(math.isfinite(value) for value in (gamma, cap, score, anchor)):
        raise SystemExit(1)
    if gamma < -1e-12 or gamma > cap + 1e-12:
        raise SystemExit(1)
    if int(item["spectral_parameter_count"]) != 136:
        raise SystemExit(1)

raise SystemExit(0)
PY
            then
                echo "[PASS] ${directory}"
            else
                echo "[FAIL] ${directory}"
                status=1
            fi
        done
    done
done

exit "${status}"
