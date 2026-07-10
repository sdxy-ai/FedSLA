#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys
import pandas as pd

METHODS = {
    "FedAvg-GIN": "strictv2_bpn_fedavg_gin_seed{seed}",
    "FedProx-GIN": "strictv2_bpn_fedprox_gin_mu1e3_seed{seed}",
    "Global-Cheb": "strictv2_bpn_global_cheb_k7_seed{seed}",
    "FedSLA-alpha0": "strictv2_bpn_fedsla_alpha0_k7_r1_seed{seed}",
    "FedSLA-SUPA-v2": "strictv2_bpn_fedsla_supa_v2_center_adapt_beta01_tau05_seed{seed}",
    "FedSSP-official-strict": "strictv2_bpn_fedssp_official_seed{seed}",
}


def get_round_col(df):
    return next((c for c in ["current_round", "curr_round", "round"] if c in df.columns), None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results")
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--seeds", default="0,1,2")
    args = p.parse_args()
    root = Path(args.root)
    seeds = [int(x) for x in args.seeds.replace(" ", ",").split(",") if x != ""]

    rows = []
    all_ok = True
    for method, template in METHODS.items():
        for seed in seeds:
            exp = template.format(seed=seed)
            result_dir = root / f"{exp}_seed_{seed}"
            metrics = result_dir / "metrics.csv"
            status = "MISSING"
            nrows = 0
            last_round = None
            supa_active = None
            best_acc = None
            if metrics.is_file():
                try:
                    df = pd.read_csv(metrics)
                    nrows = len(df)
                    rc = get_round_col(df)
                    last_round = int(float(df.iloc[-1][rc])) if rc and nrows else None
                    status = "COMPLETE" if nrows >= args.rounds and last_round >= args.rounds - 1 else "INCOMPLETE"
                    if "current_supa_active" in df.columns:
                        supa_active = float(pd.to_numeric(df["current_supa_active"], errors="coerce").fillna(0).max())
                    for col in ["best_test_accuracy", "best_acc"]:
                        if col in df.columns:
                            best_acc = float(df.iloc[-1][col]); break
                except Exception as exc:
                    status = f"BROKEN:{type(exc).__name__}"
            if method == "FedSLA-SUPA-v2" and status == "COMPLETE" and (supa_active is None or supa_active < 0.5):
                status = "COMPLETE_BUT_SUPA_INACTIVE"
            if status != "COMPLETE":
                all_ok = False
            rows.append({
                "method": method,
                "seed": seed,
                "status": status,
                "rows": nrows,
                "last_round": last_round,
                "best_acc": best_acc,
                "supa_active_max": supa_active,
                "path": str(metrics),
            })

    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()