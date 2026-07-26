from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    client = (
        ROOT / "openfgl/flcore/hytg_sp_gin_ucr/client.py"
    ).read_text(encoding="utf-8")
    server = (
        ROOT / "openfgl/flcore/hytg_sp_gin_ucr/server.py"
    ).read_text(encoding="utf-8")
    required_client = [
        'if self.ucr_mode == "off"',
        "return super().execute()",
        'reduction="none"',
        "bonferroni_one_sided_z",
        "variance_adaptive_update",
        "_split_gate_loader",
        "ucr_empirical_false_activation",
        "ucr_utility_regret",
    ]
    missing = [token for token in required_client if token not in client]
    assert not missing, missing
    assert "super().execute()" in server
    assert "ucr_decisions.csv" in server
    assert "ucr_candidates.csv" in server
    print("PASS: UCR source contract")


if __name__ == "__main__":
    main()
