#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("selected_csv")
    ap.add_argument("--output", default="scripts/run_fedsla_xn_graph_final200_v1.sh")
    ap.add_argument("--prefix", default="fedsla_xn_graph_final200_v1")
    args = ap.parse_args()
    df = pd.read_csv(args.selected_csv)
    required = {"scenario","candidate","graph_alpha","graph_lambda"}
    if not required.issubset(df.columns): raise RuntimeError(f"Missing columns: {sorted(required-set(df.columns))}")
    rows = []
    for scenario in ["mix6","mix10"]:
        part = df[df["scenario"]==scenario].sort_values("candidate")
        if len(part) != 2: raise RuntimeError(f"Expected 2 selected rows for {scenario}, found {len(part)}")
        seeds = "0 1 2 3 4" if scenario == "mix6" else "0 1 2"
        for _, row in part.iterrows():
            rows.append((scenario,float(row["graph_alpha"]),float(row["graph_lambda"]),seeds))
    lines=["#!/usr/bin/env bash","set -euo pipefail",""]
    for scenario,alpha,lam,seeds in rows:
        lines += [
            f'echo "===== {scenario} alpha={alpha:g} lambda={lam:g} ====="',
            f"for seed in {seeds}; do",
            "  GPU=0 \\", f"  SCENARIO={scenario} \\", '  SEED="${seed}" \\', "  ROUNDS=200 \\",
            f"  GRAPH_ALPHA={alpha:g} \\", f"  GRAPH_LAMBDA={lam:g} \\", "  ADAPTER_ENABLED=1 \\", "  ADAPTER_RANK=1 \\", "  ADAPTER_GAMMA=1 \\",
            "  SIMILARITY_SOURCE=delta_initial \\", f"  PREFIX={args.prefix} \\", "  FORCE=0 \\", "  bash scripts/run_fedsla_xn_graph_one.sh",
            "done", ""
        ]
    target=Path(args.output); target.write_text("\n".join(lines)+"\n",encoding="utf-8"); target.chmod(0o755)
    print(target); print(target.read_text(encoding="utf-8"))

if __name__ == "__main__": main()
