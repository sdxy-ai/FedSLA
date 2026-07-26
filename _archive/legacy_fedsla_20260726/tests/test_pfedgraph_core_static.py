#!/usr/bin/env python3
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = (
    ROOT / "scripts" / "run_pfedgraph_core.py"
).read_text(encoding="utf-8")
UTILS = (
    ROOT / "scripts" / "pfedgraph_core_utils.py"
).read_text(encoding="utf-8")


def require(text: str, fragment: str) -> None:
    if fragment not in text:
        raise AssertionError(f"Missing fragment: {fragment}")


def forbid(text: str, fragment: str) -> None:
    if fragment in text:
        raise AssertionError(f"Forbidden fragment: {fragment}")


def main() -> None:
    require(RUNNER, "base.train_base(")
    require(RUNNER, "model.shared_state()")
    require(RUNNER, "model.load_shared_state(")
    require(RUNNER, "infer_collaboration_graph(")
    require(RUNNER, "similarity_reward = (")
    require(RUNNER, "total_loss = task_loss - similarity_reward")
    require(RUNNER, '"upload_params": int(shared_core_params)')
    require(RUNNER, '"effective_adapter_params": 0')
    require(RUNNER, "runtime.incoming_core_state = clone_state(")
    require(UTILS, "p + (alpha / 2) * s_i")
    require(UTILS, "project_probability_simplex(")
    forbid(RUNNER, "shared_uploads.append(full_state)")
    forbid(UTILS, "data.y")
    forbid(UTILS, "test_macro_f1")
    forbid(UTILS, "val_macro_f1")
    print("[STATIC PASS] pFedGraph-Core guardrails")


if __name__ == "__main__":
    main()
