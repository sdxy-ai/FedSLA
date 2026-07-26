#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path

p=argparse.ArgumentParser(); p.add_argument('run_dir'); a=p.parse_args(); root=Path(a.run_dir)
for name in ['config.json','metrics.csv','client_metrics.csv','prox_diagnostics.csv','run_complete.json']:
    if not (root/name).is_file(): raise SystemExit(f'[SMOKE FAIL] missing {name}')
config=json.loads((root/'config.json').read_text())
rows=list(csv.DictReader((root/'prox_diagnostics.csv').open()))
clients={'mix6':6,'mix10':10,'twitch6':6,'webkb3':3}[config['scenario']]
expected=int(config['rounds'])*clients
if len(rows)!=expected: raise SystemExit(f'[SMOKE FAIL] prox rows={len(rows)} expected={expected}')
for row in rows:
    for key in ['core_drift_l2','core_relative_drift','final_prox_squared']:
        if not math.isfinite(float(row[key])): raise SystemExit(f'[SMOKE FAIL] nonfinite {key}')
if float(config['prox_mu'])>0 and not any(float(r['final_prox_squared'])>0 for r in rows):
    raise SystemExit('[SMOKE FAIL] proximal term never activated')
client=list(csv.DictReader((root/'client_metrics.csv').open()))
if client and int(float(client[0].get('effective_adapter_params',138)))!=138:
    raise SystemExit('[SMOKE FAIL] adapter params are not 138')
print('[FEDSLA-PROX SMOKE PASS]')
print(f"rounds={config['rounds']} clients={clients} mu={config['prox_mu']} mean_rel_drift={sum(float(r['core_relative_drift']) for r in rows)/len(rows):.6g}")
