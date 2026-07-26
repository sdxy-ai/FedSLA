#!/usr/bin/env python3
from __future__ import annotations
import argparse,csv,glob,json
from collections import defaultdict
from pathlib import Path
from statistics import mean,stdev

def read(p):
    with Path(p).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def sd(v):return stdev(v) if len(v)>1 else 0.0
p=argparse.ArgumentParser();p.add_argument('patterns',nargs='+');p.add_argument('--output-dir',default='results/fedsla_prox_mechanism_analysis');a=p.parse_args()
rows=[]
for pattern in a.patterns:
  for raw in glob.glob(pattern):
    d=Path(raw); q=d/'prox_diagnostics.csv'
    if not q.is_file():continue
    c=json.loads((d/'config.json').read_text()); rr=read(q)
    rows.append({'scenario':c['scenario'],'seed':c['seed'],'prox_mu':c['prox_mu'],'decision_count':len(rr),
      'mean_core_drift_l2':mean(float(x['core_drift_l2']) for x in rr),'std_core_drift_l2':sd([float(x['core_drift_l2']) for x in rr]),
      'mean_core_relative_drift':mean(float(x['core_relative_drift']) for x in rr),
      'mean_final_prox_squared':mean(float(x['final_prox_squared']) for x in rr),
      'mean_final_prox_penalty':mean(float(x['final_prox_penalty']) for x in rr)})
if not rows:raise SystemExit('No FedSLA-Prox diagnostics found')
out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
with (out/'fedsla_prox_mechanism_seed.csv').open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
g=defaultdict(list)
for r in rows:g[r['scenario']].append(r)
summary=[]
for s,rs in sorted(g.items()):summary.append({'scenario':s,'seed_count':len(rs),'prox_mu':mean(float(r['prox_mu']) for r in rs),'mean_core_drift_l2':mean(r['mean_core_drift_l2'] for r in rs),'mean_core_relative_drift':mean(r['mean_core_relative_drift'] for r in rs),'mean_final_prox_penalty':mean(r['mean_final_prox_penalty'] for r in rs)})
with (out/'fedsla_prox_mechanism_summary.csv').open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
for r in summary:print(r)
