#!/usr/bin/env python3
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT/"scripts"/"run_fedsla_xn_graph.py").read_text(encoding="utf-8")

def require(x):
    if x not in TEXT: raise AssertionError(f"Missing: {x}")

def forbid(x):
    if x in TEXT: raise AssertionError(f"Forbidden: {x}")

def main():
    require("shared_after_base = model.shared_state()")
    require("base.train_adapter(model, data, train_mask, args)")
    require("runtime.incoming_core_state = clone_state(aggregates[target])")
    require("infer_collaboration_graph(")
    require("build_personalized_aggregates(")
    require('"effective_adapter_params": adapter_params')
    require('"upload_params": int(core_params)')
    require("total_loss = task_loss - reward")
    forbid("uploads.append(runtime.state)")
    print("[STATIC PASS] FedSLA-XN+Graph guardrails")

if __name__ == "__main__": main()
