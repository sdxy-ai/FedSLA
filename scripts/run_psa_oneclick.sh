#!/usr/bin/env bash
set -Eeuo pipefail

# ================================================================
# FedSLA-PSA one-click controller
# Place this file at: OpenFGL/scripts/run_psa_oneclick.sh
# Run from repository root, for example:
#   PHASE=stage0 GPU=0 bash scripts/run_psa_oneclick.sh
#
# PHASE values:
#   check   : interface/static/unit checks only
#   smoke   : checks + identity smoke + mechanism smoke
#   stage0  : checks + smoke + 30-round propagation-position screen
#   stage1  : checks + full 30-round ablation
#   stage2  : checks + 100-round final comparison
#   auto    : stage0, and continue to stage1/stage2 only when each gate passes
# ================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"

PHASE="${PHASE:-stage0}"
GPU="${GPU:-0}"
USE_CUDA="${USE_CUDA:-1}"
CLIENTS="${CLIENTS:-10}"
FORCE="${FORCE:-0}"
FORCE_SMOKE="${FORCE_SMOKE:-1}"
SKIP_SMOKE="${SKIP_SMOKE:-0}"

STAGE0_DATASETS="${STAGE0_DATASETS:-PROTEINS DD}"
STAGE0_SEEDS="${STAGE0_SEEDS:-0 1}"
STAGE0_ROUNDS="${STAGE0_ROUNDS:-30}"
STAGE0_ARMS="${STAGE0_ARMS:-global readout layer1 layer2 all}"

STAGE1_DATASETS="${STAGE1_DATASETS:-PROTEINS NCI1 DD}"
STAGE1_SEEDS="${STAGE1_SEEDS:-0 1}"
STAGE1_ROUNDS="${STAGE1_ROUNDS:-30}"
STAGE1_ARMS="${STAGE1_ARMS:-global readout layer1 layer2 all all_readout mlp_all}"

STAGE2_DATASETS="${STAGE2_DATASETS:-PROTEINS NCI1 DD}"
STAGE2_SEEDS="${STAGE2_SEEDS:-0 1 2}"
STAGE2_ROUNDS="${STAGE2_ROUNDS:-100}"
PSA_FINAL_PLACEMENT="${PSA_FINAL_PLACEMENT:-}"

IDENTITY_DATASET="${IDENTITY_DATASET:-PROTEINS}"
IDENTITY_SEED="${IDENTITY_SEED:-0}"
IDENTITY_ROUNDS="${IDENTITY_ROUNDS:-3}"
MECHANISM_DATASET="${MECHANISM_DATASET:-PROTEINS}"
MECHANISM_SEED="${MECHANISM_SEED:-0}"
MECHANISM_ROUNDS="${MECHANISM_ROUNDS:-3}"

LOG_DIR="results/logs_psa"
mkdir -p "${LOG_DIR}"
PIPELINE_LOG="${LOG_DIR}/psa_oneclick_${PHASE}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${PIPELINE_LOG}") 2>&1

on_error() {
  local code=$?
  echo
  echo "[PIPELINE FAILED] exit=${code} line=${BASH_LINENO[0]} command=${BASH_COMMAND}" >&2
  echo "[LOG] ${PIPELINE_LOG}" >&2
  exit "${code}"
}
trap on_error ERR

banner() {
  echo
  echo "================================================================"
  echo "$1"
  echo "================================================================"
}

require_file() {
  [[ -f "$1" ]] || {
    echo "[FATAL] Missing required file: $1" >&2
    exit 2
  }
}

csv_value() {
  local path="$1"
  local field="$2"
  python - "$path" "$field" <<'PY'
import csv
import sys
from pathlib import Path

path = Path(sys.argv[1])
field = sys.argv[2]
if not path.is_file():
    raise SystemExit(2)
with path.open(newline="", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))
if not rows:
    raise SystemExit(3)
print(rows[0].get(field, ""))
PY
}

preflight() {
  banner "PSA preflight"
  echo "repo=${REPO_ROOT}"
  echo "phase=${PHASE} gpu=${GPU} use_cuda=${USE_CUDA}"
  echo "CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG}"
  echo "PYTHONPATH=${PYTHONPATH}"

  local required=(
    openfgl/flcore/hytg_sp_gin/model.py
    openfgl/flcore/hytg_sp_gin/client.py
    openfgl/flcore/hytg_sp_gin/server.py
    openfgl/flcore/hytg_sp_gin_psa/__init__.py
    openfgl/flcore/hytg_sp_gin_psa/model.py
    openfgl/flcore/hytg_sp_gin_psa/client.py
    openfgl/flcore/hytg_sp_gin_psa/server.py
    openfgl/flcore/hytg_sp_gin_psa/psa_utils.py
    scripts/audit_psa_interfaces.py
    scripts/check_psa_smoke.py
    scripts/analyze_psa_positions.py
    scripts/run_hytg_sp_gin_psa.sh
    scripts/run_psa_identity_smoke.sh
    scripts/run_psa_mechanism_smoke.sh
    scripts/run_psa_stage0_positions_30r.sh
    scripts/run_psa_stage1_ablation_30r.sh
    scripts/run_psa_stage2_100r.sh
    tests/test_hytg_sp_gin_psa_utils.py
    tests/test_hytg_sp_gin_psa_model.py
    tests/test_hytg_sp_gin_psa_source_contract.py
    tests/test_analyze_psa_positions.py
  )
  for path in "${required[@]}"; do
    require_file "${path}"
  done

  python - <<'PY'
from __future__ import annotations

import ast
import py_compile
import shutil
from datetime import datetime
from pathlib import Path

path = Path("openfgl/utils/basic_utils.py")
source = path.read_text(encoding="utf-8")

client_block = '''    if args.fl_algorithm == "hytg_sp_gin_psa":
        from openfgl.flcore.hytg_sp_gin_psa.client import (
            HyTGSPGINPSAClient,
        )
        return HyTGSPGINPSAClient(
            args,
            client_id,
            data,
            data_dir,
            message_pool,
            device,
        )

'''

server_block = '''    if args.fl_algorithm == "hytg_sp_gin_psa":
        from openfgl.flcore.hytg_sp_gin_psa.server import (
            HyTGSPGINPSAServer,
        )
        return HyTGSPGINPSAServer(
            args,
            global_data,
            data_dir,
            message_pool,
            device,
        )

'''


def find_function(tree: ast.Module, name: str) -> ast.FunctionDef:
    matches = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one top-level function {name}, "
            f"found {len(matches)}"
        )
    return matches[0]


def insertion_line(function: ast.FunctionDef) -> int:
    body = list(function.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return int(body[0].end_lineno)
    return int(function.lineno)


need_client = "HyTGSPGINPSAClient" not in source
need_server = "HyTGSPGINPSAServer" not in source

if need_client or need_server:
    backup_dir = Path("results/code_backups")
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup = backup_dir / (
        "basic_utils.py.before_psa_registration_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    shutil.copy2(path, backup)
    print(f"[BACKUP] {backup}")

    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    insertions = []

    if need_client:
        insertions.append(
            (
                insertion_line(find_function(tree, "load_client")),
                client_block,
            )
        )
    if need_server:
        insertions.append(
            (
                insertion_line(find_function(tree, "load_server")),
                server_block,
            )
        )

    for index, block in sorted(insertions, reverse=True):
        lines.insert(index, block)

    patched = "".join(lines)
    ast.parse(patched)
    path.write_text(patched, encoding="utf-8")
    py_compile.compile(str(path), doraise=True)
    print("[PATCHED] PSA client/server registration")
else:
    print("[SKIP] PSA registration already exists")

verified = path.read_text(encoding="utf-8")
tree = ast.parse(verified)
client_node = find_function(tree, "load_client")
server_node = find_function(tree, "load_server")
client_source = ast.get_source_segment(verified, client_node) or ""
server_source = ast.get_source_segment(verified, server_node) or ""

assert "HyTGSPGINPSAClient" in client_source, (
    "PSA client registration patch failed"
)
assert "HyTGSPGINPSAServer" in server_source, (
    "PSA server registration patch failed"
)
print("[PASS] PSA client/server registration")
PY

  python scripts/audit_psa_interfaces.py \
    --output-dir results/psa_interface_audit

  python -m py_compile \
    openfgl/flcore/hytg_sp_gin_psa/*.py \
    scripts/audit_psa_interfaces.py \
    scripts/check_psa_smoke.py \
    scripts/analyze_psa_positions.py

  local shell_scripts=(
    scripts/run_hytg_sp_gin_psa.sh
    scripts/run_psa_identity_smoke.sh
    scripts/run_psa_mechanism_smoke.sh
    scripts/run_psa_stage0_positions_30r.sh
    scripts/run_psa_stage1_ablation_30r.sh
    scripts/run_psa_stage2_100r.sh
  )
  for script in "${shell_scripts[@]}"; do
    bash -n "${script}"
  done
  echo "[PASS] Python and shell syntax"

  python tests/test_hytg_sp_gin_psa_utils.py
  python tests/test_hytg_sp_gin_psa_model.py
  python tests/test_hytg_sp_gin_psa_source_contract.py
  python tests/test_analyze_psa_positions.py

  if [[ "${USE_CUDA}" == "1" ]]; then
    python - "${GPU}" <<'PY'
import os
import sys
import torch

gpu = int(sys.argv[1])
assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") in {":4096:8", ":16:8"}
assert torch.cuda.is_available(), "CUDA requested but torch.cuda.is_available() is False"
torch.use_deterministic_algorithms(True)
device = torch.device(f"cuda:{gpu}")
x = torch.randn(32, 16, device=device, requires_grad=True)
w = torch.randn(16, 8, device=device, requires_grad=True)
(x @ w).square().mean().backward()
print("[PASS] deterministic CUDA CuBLAS precheck")
PY
  fi
  echo "[PASS] preflight complete"
}

run_smokes() {
  if [[ "${SKIP_SMOKE}" == "1" ]]; then
    echo "[SKIP] smoke tests requested by SKIP_SMOKE=1"
    return
  fi

  banner "PSA parent identity smoke"
  GPU="${GPU}" \
  USE_CUDA="${USE_CUDA}" \
  DATASET="${IDENTITY_DATASET}" \
  CLIENTS="${CLIENTS}" \
  SEED="${IDENTITY_SEED}" \
  ROUNDS="${IDENTITY_ROUNDS}" \
  FORCE="${FORCE_SMOKE}" \
  bash scripts/run_psa_identity_smoke.sh

  banner "PSA propagation mechanism smoke"
  GPU="${GPU}" \
  USE_CUDA="${USE_CUDA}" \
  DATASET="${MECHANISM_DATASET}" \
  CLIENTS="${CLIENTS}" \
  SEED="${MECHANISM_SEED}" \
  ROUNDS="${MECHANISM_ROUNDS}" \
  FORCE="${FORCE_SMOKE}" \
  bash scripts/run_psa_mechanism_smoke.sh
}

run_stage0() {
  banner "PSA Stage 0: propagation-position screen"
  GPU="${GPU}" \
  USE_CUDA="${USE_CUDA}" \
  DATASETS="${STAGE0_DATASETS}" \
  SEEDS="${STAGE0_SEEDS}" \
  CLIENTS="${CLIENTS}" \
  ROUNDS="${STAGE0_ROUNDS}" \
  FORCE="${FORCE}" \
  ARMS="${STAGE0_ARMS}" \
  bash scripts/run_psa_stage0_positions_30r.sh

  rm -rf results/psa_stage0_analysis
  python scripts/analyze_psa_positions.py \
    'results/psa_stage0_*' \
    --output-dir results/psa_stage0_analysis \
    --stage screen

  echo
  column -s, -t results/psa_stage0_analysis/psa_go_nogo.csv || \
    cat results/psa_stage0_analysis/psa_go_nogo.csv
}

run_stage1() {
  banner "PSA Stage 1: full ablation"
  GPU="${GPU}" \
  USE_CUDA="${USE_CUDA}" \
  DATASETS="${STAGE1_DATASETS}" \
  SEEDS="${STAGE1_SEEDS}" \
  CLIENTS="${CLIENTS}" \
  ROUNDS="${STAGE1_ROUNDS}" \
  FORCE="${FORCE}" \
  ARMS="${STAGE1_ARMS}" \
  bash scripts/run_psa_stage1_ablation_30r.sh

  rm -rf results/psa_stage1_analysis
  python scripts/analyze_psa_positions.py \
    'results/psa_stage1_*' \
    --output-dir results/psa_stage1_analysis \
    --stage ablation

  echo
  column -s, -t results/psa_stage1_analysis/psa_go_nogo.csv || \
    cat results/psa_stage1_analysis/psa_go_nogo.csv
}

resolve_final_placement() {
  if [[ -n "${PSA_FINAL_PLACEMENT}" ]]; then
    echo "${PSA_FINAL_PLACEMENT}"
    return
  fi
  local go_no_go="results/psa_stage1_analysis/psa_go_nogo.csv"
  if [[ ! -f "${go_no_go}" ]]; then
    echo "[FATAL] PSA_FINAL_PLACEMENT is empty and ${go_no_go} is missing" >&2
    exit 5
  fi
  local best
  best="$(csv_value "${go_no_go}" best_arm)"
  if [[ -z "${best}" ]]; then
    echo "[FATAL] Cannot resolve best_arm from ${go_no_go}" >&2
    exit 6
  fi
  echo "${best}"
}

run_stage2() {
  local placement
  placement="$(resolve_final_placement)"
  case "${placement}" in
    layer1|layer2|all|all_readout) ;;
    *)
      echo "[FATAL] Invalid final placement: ${placement}" >&2
      exit 7
      ;;
  esac

  banner "PSA Stage 2: 100-round final comparison (${placement})"
  GPU="${GPU}" \
  USE_CUDA="${USE_CUDA}" \
  DATASETS="${STAGE2_DATASETS}" \
  SEEDS="${STAGE2_SEEDS}" \
  CLIENTS="${CLIENTS}" \
  ROUNDS="${STAGE2_ROUNDS}" \
  FORCE="${FORCE}" \
  PSA_FINAL_PLACEMENT="${placement}" \
  bash scripts/run_psa_stage2_100r.sh

  rm -rf results/psa_stage2_analysis
  python scripts/analyze_psa_positions.py \
    'results/psa_stage2_*' \
    --output-dir results/psa_stage2_analysis \
    --stage final

  echo
  column -s, -t results/psa_stage2_analysis/psa_go_nogo.csv || \
    cat results/psa_stage2_analysis/psa_go_nogo.csv
}

preflight

case "${PHASE}" in
  check)
    ;;
  smoke)
    run_smokes
    ;;
  stage0)
    run_smokes
    run_stage0
    ;;
  stage1)
    run_stage1
    ;;
  stage2)
    run_stage2
    ;;
  auto)
    run_smokes
    run_stage0
    stage0_decision="$(csv_value results/psa_stage0_analysis/psa_go_nogo.csv decision)"
    if [[ "${stage0_decision}" != "PROCEED_PSA_TO_ABLATION_30R" ]]; then
      echo "[AUTO STOP] Stage 0 decision=${stage0_decision}"
      exit 0
    fi

    run_stage1
    stage1_decision="$(csv_value results/psa_stage1_analysis/psa_go_nogo.csv decision)"
    if [[ "${stage1_decision}" != "PROCEED_PSA_TO_100R" ]]; then
      echo "[AUTO STOP] Stage 1 decision=${stage1_decision}"
      exit 0
    fi

    run_stage2
    ;;
  *)
    echo "[FATAL] Unknown PHASE=${PHASE}" >&2
    echo "Allowed: check smoke stage0 stage1 stage2 auto" >&2
    exit 8
    ;;
esac

banner "PSA pipeline completed"
echo "phase=${PHASE}"
echo "log=${PIPELINE_LOG}"