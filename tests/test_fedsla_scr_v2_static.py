#!/usr/bin/env python3
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = (
    ROOT / "scripts" / "run_fedsla_scr_v2.py"
).read_text(encoding="utf-8")
UTILS = (
    ROOT / "scripts" / "fedsla_scr_v2_utils.py"
).read_text(encoding="utf-8")


def require(text: str, fragment: str) -> None:
    if fragment not in text:
        raise AssertionError(f"Missing fragment: {fragment}")


def forbid(text: str, fragment: str) -> None:
    if fragment in text:
        raise AssertionError(f"Forbidden fragment: {fragment}")


def main() -> None:
    require(RUNNER, "shared_upload = model.shared_state()")
    require(RUNNER, "adapter_task_demand_summary(")
    require(RUNNER, "build_structure_task_route(")
    require(RUNNER, "task_summary_upload_floats")
    require(RUNNER, "runtime.incoming_candidate")
    require(RUNNER, "base.paired_bootstrap_lcb(")
    require(UTILS, "structure_compatibility")
    require(UTILS, "task_compatibility")
    require(
        UTILS,
        "structure_compatibility\n            * torch.pow(",
    )
    require(UTILS, "torch.cat([positive, negative]")

    forbid(RUNNER, "uploads.append(runtime.state)")
    forbid(RUNNER, "model.adapter_state()")
    forbid(RUNNER, "model.load_adapter_state(")
    forbid(RUNNER, "data.y,\n            structure_temperature")
    forbid(UTILS, "data.y")
    forbid(UTILS, "calibration_mask")
    forbid(UTILS, "test_mask")

    print("[FEDSLA-SCR-V2 STATIC PASS]")


if __name__ == "__main__":
    main()
