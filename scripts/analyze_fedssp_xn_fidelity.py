#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np


def read_rows(path: Path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patterns", nargs="+")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()
    roots=[]
    for pattern in args.patterns:
        roots += [Path(x) for x in glob.glob(pattern)]
    roots=sorted({p.resolve() for p in roots if p.is_dir()})
    out=Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    rows=[]
    for root in roots:
        cfg=json.loads((root/'config.json').read_text())
        diag=read_rows(root/'fedssp_diagnostics.csv')
        ratios=[]; weighted=[]; task=[]
        tau=float(cfg.get('tau_weight',100.0))
        for r in diag:
            t=max(float(r['task_loss']),1e-12)
            c=tau*float(r['consensus_loss'])
            ratios.append(c/t); weighted.append(c); task.append(t)
        rows.append({
            'run':root.name,
            'scenario':cfg.get('scenario'),
            'seed':cfg.get('seed'),
            'spectrum_mode':cfg.get('spectrum_mode','low_legacy'),
            'gain_activation':cfg.get('gain_activation','tanh_legacy'),
            'tau_weight':tau,
            'median_task_loss':float(np.median(task)),
            'median_weighted_consensus':float(np.median(weighted)),
            'median_consensus_to_task_ratio':float(np.median(ratios)),
            'p95_consensus_to_task_ratio':float(np.quantile(ratios,0.95)),
            'max_consensus_to_task_ratio':float(np.max(ratios)),
        })
    path=out/'fedssp_xn_fidelity_summary.csv'
    if rows:
        with path.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps(rows,indent=2))
    print('Saved to',path)

if __name__=='__main__':
    main()
