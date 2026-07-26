#!/usr/bin/env python3
"""Static guardrails for the FedProx-Core implementation."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    ROOT / "scripts" / "run_fedprox_core.py"
).read_text(encoding="utf-8")


def require(text: str) -> None:
    if text not in SOURCE:
        raise AssertionError(f"Missing required code fragment: {text}")


def forbid(text: str) -> None:
    if text in SOURCE:
        raise AssertionError(f"Forbidden code fragment found: {text}")


def main() -> None:
    require("shared_named_parameters")
    require("name.startswith(shared_prefix)")
    require("adapter_token not in name")
    require("0.5 * args.fedprox_mu * raw_penalty")
    require('base.model_for_client(')
    require('"none",')
    require("base.weighted_average_states(")
    require("if args.fedprox_mu == 0.0:")
    require("base.train_base(")
    forbid("model.state_dict(), global_shared_state")
    print("[STATIC PASS] FedProx-Core guardrails are present")


if __name__ == "__main__":
    main()
