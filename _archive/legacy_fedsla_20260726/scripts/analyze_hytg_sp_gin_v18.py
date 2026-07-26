from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", required=True)
    args = parser.parse_args()

    result_dir = Path(args.result_dir)
    path = result_dir / "hytg_clusters.jsonl"

    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        for item in record.get("adapter_gates", []):
            rows.append({
                "round": int(record["round"]),
                "client_id": int(item["client_id"]),
                "candidate_gate": float(item.get("candidate_gate", 0.0)),
                "effective_gate": float(item.get("applied_gate", 0.0)),
                "accepted": int(item.get("accepted", 0)),
                "val_relative_gain": float(item.get("val_relative_gain", 0.0)),
                "val_base_loss": float(item.get("val_base_loss", 0.0)),
                "val_candidate_loss": float(item.get("val_candidate_loss", 0.0)),
                "adapter_norm": float(item.get("adapter_parameter_norm", 0.0)),
            })

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("No adapter diagnostics found")

    print("Per-client summary:")
    print(
        frame.groupby("client_id").agg(
            acceptance_rate=("accepted", "mean"),
            candidate_gate_mean=("candidate_gate", "mean"),
            effective_gate_mean=("effective_gate", "mean"),
            val_gain_mean=("val_relative_gain", "mean"),
            val_gain_min=("val_relative_gain", "min"),
            adapter_norm_last=("adapter_norm", "last"),
        ).reset_index().to_string(index=False)
    )

    print("\nPer-round summary:")
    print(
        frame.groupby("round").agg(
            acceptance_rate=("accepted", "mean"),
            candidate_gate_mean=("candidate_gate", "mean"),
            effective_gate_mean=("effective_gate", "mean"),
            val_gain_mean=("val_relative_gain", "mean"),
        ).reset_index().to_string(index=False)
    )


if __name__ == "__main__":
    main()
