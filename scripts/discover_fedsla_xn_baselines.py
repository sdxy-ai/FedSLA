#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result-root", default="results")
    ap.add_argument("--rounds", type=int, default=200)
    args = ap.parse_args()
    rows = []
    for root in Path(args.result_root).iterdir():
        cfg_path = root/"config.json"
        if not (root.is_dir() and cfg_path.is_file() and (root/"metrics.csv").is_file() and (root/"client_metrics.csv").is_file()):
            continue
        try: cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception: continue
        method = str(cfg.get("method", "")); scenario = str(cfg.get("scenario", "")); rounds = int(cfg.get("rounds", -1)); seed = int(cfg.get("seed", -1)); rank = int(cfg.get("adapter_rank", 0))
        if scenario in {"mix6", "mix10"} and rounds == args.rounds and method in {"shared", "always", "pfedgraph", "fedsla_xn_graph"}:
            rows.append((scenario, method, seed, rank, str(root)))
    print("scenario\tmethod\tseed\tadapter_rank\trun_dir")
    for row in sorted(rows): print("\t".join(map(str, row)))


if __name__ == "__main__": main()
