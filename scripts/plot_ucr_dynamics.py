#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    decisions = pd.read_csv(args.result_dir / "ucr_decisions.csv")
    output = args.output_dir or (args.result_dir / "ucr_plots")
    output.mkdir(parents=True, exist_ok=True)

    for client_id, group in decisions.groupby("client_id"):
        group = group.sort_values("round")
        plt.figure(figsize=(8, 4.5))
        plt.plot(group["round"], group["selected_gamma"], marker="o")
        plt.xlabel("Communication round")
        plt.ylabel("Selected gamma")
        plt.title(f"UCR gate trajectory — client {client_id}")
        plt.tight_layout()
        plt.savefig(output / f"client_{int(client_id)}_gamma.png", dpi=180)
        plt.close()

        plt.figure(figsize=(8, 4.5))
        plt.plot(
            group["round"],
            group["selected_decision_mean_gain"],
            marker="o",
            label="decision mean",
        )
        plt.plot(
            group["round"],
            group["selected_audit_mean_gain"],
            marker="x",
            label="audit mean",
        )
        plt.axhline(0.0, linewidth=1.0)
        plt.xlabel("Communication round")
        plt.ylabel("Paired NLL gain")
        plt.title(f"UCR utility trajectory — client {client_id}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output / f"client_{int(client_id)}_utility.png", dpi=180)
        plt.close()

    decisions.to_csv(output / "ucr_dynamics_source.csv", index=False)
    print(f"Saved plots to: {output}")


if __name__ == "__main__":
    main()
