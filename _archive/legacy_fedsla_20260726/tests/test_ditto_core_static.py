#!/usr/bin/env python3
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    ROOT / "scripts" / "run_ditto_core.py"
).read_text(encoding="utf-8")


def require(fragment: str) -> None:
    if fragment not in SOURCE:
        raise AssertionError(f"Missing fragment: {fragment}")


def forbid(fragment: str) -> None:
    if fragment in SOURCE:
        raise AssertionError(f"Forbidden fragment: {fragment}")


def main() -> None:
    require("base.train_base(")
    require("shared_named_parameters")
    require("set_personal_core_scope")
    require("model.load_shared_state(runtime.personal_core_state)")
    require("runtime.global_branch_state = global_branch_state")
    require("runtime.personal_core_state = clone_state(")
    require("base.weighted_average_states(")
    require("0.5 * args.ditto_lambda * raw_penalty")
    require('"personalized_core_params": int(')
    require('"upload_params": int(shared_core_params)')
    forbid("shared_uploads.append(personal_core_state)")
    print("[STATIC PASS] Ditto-Core guardrails are present")


if __name__ == "__main__":
    main()
