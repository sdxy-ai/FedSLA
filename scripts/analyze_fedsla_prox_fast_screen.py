#!/usr/bin/env python3
"""Validation-only six-run Go/No-Go analysis for FedSLA-Prox."""
from __future__ import annotations
import argparse, csv, glob, json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Mapping, Sequence, Tuple


def read_csv(path):
    with Path(path).open(encoding='utf-8', newline='') as f: return list(csv.DictReader(f))

def discover(patterns, legacy=False):
    found=set()
    for pattern in patterns:
        for raw in glob.glob(pattern):
            p=Path(raw)
            required=['config.json','metrics.csv','client_metrics.csv']
            if p.is_dir() and all((p/x).is_file() for x in required) and (legacy or (p/'run_complete.json').is_file()): found.add(p.resolve())
    return sorted(found)

def parse_horizons(raw): return {k:int(v) for k,v in (x.split('=') for x in raw.split(','))}
def sd(v): return stdev(v) if len(v)>1 else 0.0

def select_runs(patterns, horizons, method, prox=False, legacy=False):
    out={}
    for path in discover(patterns, legacy=legacy):
        config=json.loads((path/'config.json').read_text())
        if prox:
            if str(config.get('method'))!='fedsla_prox': continue
        elif str(config.get('method'))!=method: continue
        scenario=str(config['scenario']); seed=int(config['seed'])
        if scenario not in horizons: continue
        rows=[r for r in read_csv(path/'metrics.csv') if int(r['round'])<horizons[scenario]]
        if not rows: continue
        selected=min(rows, key=lambda r:(-float(r['mean_val_macro_f1']),int(r['round'])))
        client=[r for r in read_csv(path/'client_metrics.csv') if int(r['round'])==int(selected['round'])]
        adapter_gain=mean([float(r.get('val_macro_f1_gain',0)) for r in client]) if client else 0.0
        diagnostics=[]
        diag=path/'prox_diagnostics.csv'
        if diag.is_file(): diagnostics=[r for r in read_csv(diag) if int(r['round'])<=int(selected['round'])]
        key=(scenario,seed)
        if key in out: raise RuntimeError(f'duplicate run {key}')
        out[key]={
            'run_dir':str(path),'selected_round':int(selected['round']),
            'val':float(selected['mean_val_macro_f1']),
            'test_diag':float(selected['mean_test_macro_f1']),
            'worst_diag':float(selected['worst_test_macro_f1']),
            'adapter_val_gain':adapter_gain,
            'mean_relative_drift':mean([float(r['core_relative_drift']) for r in diagnostics]) if diagnostics else 0.0,
            'mean_prox_penalty':mean([float(r['final_prox_penalty']) for r in diagnostics]) if diagnostics else 0.0,
        }
    if not out: raise RuntimeError(f'No runs found prox={prox} method={method}')
    return out

def write(path, rows):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--prox',nargs='+',required=True); p.add_argument('--fedsla',nargs='+',required=True)
    p.add_argument('--horizons',default='mix6=80,mix10=120'); p.add_argument('--minimum-meaningful-gain',type=float,default=0.005)
    p.add_argument('--maximum-other-scenario-harm',type=float,default=0.005); p.add_argument('--maximum-adapter-gain-loss',type=float,default=0.002)
    p.add_argument('--output-dir',default='results/fedsla_prox_fast_screen_analysis'); a=p.parse_args()
    horizons=parse_horizons(a.horizons)
    prox=select_runs(a.prox,horizons,'fedsla_prox',prox=True)
    baseline_all=select_runs(a.fedsla,horizons,'always',legacy=True)
    baseline={key:baseline_all[key] for key in prox if key in baseline_all}
    if set(baseline)!=set(prox): raise RuntimeError(f'baseline missing keys {sorted(set(prox)-set(baseline))}')
    seed_rows=[]; grouped=defaultdict(list)
    for key in sorted(prox):
        x=prox[key]; b=baseline[key]
        row={'scenario':key[0],'seed':key[1],'horizon':horizons[key[0]],
             'prox_selected_round':x['selected_round'],'fedsla_selected_round':b['selected_round'],
             'prox_selected_val_macro_f1':x['val'],'fedsla_selected_val_macro_f1':b['val'],
             'prox_minus_fedsla_val_gain':x['val']-b['val'],
             'prox_test_macro_f1_diagnostic':x['test_diag'],'fedsla_test_macro_f1_diagnostic':b['test_diag'],
             'prox_worst_test_macro_f1_diagnostic':x['worst_diag'],'fedsla_worst_test_macro_f1_diagnostic':b['worst_diag'],
             'worst_test_gain_diagnostic':x['worst_diag']-b['worst_diag'],
             'prox_adapter_val_gain':x['adapter_val_gain'],'fedsla_adapter_val_gain':b['adapter_val_gain'],
             'adapter_val_gain_delta':x['adapter_val_gain']-b['adapter_val_gain'],
             'mean_core_relative_drift':x['mean_relative_drift'],'mean_prox_penalty':x['mean_prox_penalty']}
        seed_rows.append(row); grouped[key[0]].append(row)
    summary=[]; passes={}; nonharm={}
    for scenario,rows in sorted(grouped.items()):
        gains=[r['prox_minus_fedsla_val_gain'] for r in rows]; adapter=[r['adapter_val_gain_delta'] for r in rows]
        mg=mean(gains); pos=sum(v>0 for v in gains); ad=mean(adapter)
        active=mean([r['mean_prox_penalty'] for r in rows])>0 and mean([r['mean_core_relative_drift'] for r in rows])>0
        horizon_ok=mean([r['prox_selected_round'] for r in rows]) < 0.9*horizons[scenario]
        passed=mg>=a.minimum_meaningful_gain and pos>=2 and ad>=-a.maximum_adapter_gain_loss and active
        safe=mg>=-a.maximum_other_scenario_harm
        passes[scenario]=passed; nonharm[scenario]=safe
        summary.append({'scenario':scenario,'seed_count':len(rows),'horizon':horizons[scenario],
            'mean_prox_minus_fedsla_val_gain':mg,'std_prox_minus_fedsla_val_gain':sd(gains),
            'positive_seed_count':pos,'mean_adapter_val_gain_delta':ad,
            'mean_worst_test_gain_diagnostic':mean([r['worst_test_gain_diagnostic'] for r in rows]),
            'mean_core_relative_drift':mean([r['mean_core_relative_drift'] for r in rows]),
            'mean_prox_penalty':mean([r['mean_prox_penalty'] for r in rows]),
            'mean_selected_round':mean([r['prox_selected_round'] for r in rows]),
            'prox_active':int(active),'horizon_pass':int(horizon_ok),'scenario_pass':int(passed),'scenario_nonharm':int(safe)})
    decision='GO_FINAL200' if any(passes.values()) and all(nonharm.values()) else 'NO_GO_FREEZE_FEDSLA_XN'
    out=Path(a.output_dir); write(out/'fedsla_prox_fast_screen_seed.csv',seed_rows); write(out/'fedsla_prox_fast_screen_summary.csv',summary)
    payload={'decision':decision,'decision_uses_validation_only':True,'minimum_meaningful_gain':a.minimum_meaningful_gain,
             'maximum_other_scenario_harm':a.maximum_other_scenario_harm,'maximum_adapter_gain_loss':a.maximum_adapter_gain_loss,
             'scenario_passes':passes,'scenario_nonharm':nonharm,
             'next_action':'Run eight 200-round FedSLA-Prox experiments.' if decision=='GO_FINAL200' else 'Freeze FedSLA-XN and start paper writing; do not search more proximal coefficients.'}
    (out/'fedsla_prox_go_no_go.json').write_text(json.dumps(payload,indent=2,sort_keys=True))
    print('\n=== FEDSLA-PROX FAST SCREEN ===')
    for r in summary: print(f"{r['scenario']:8s} prox-xn(val)={r['mean_prox_minus_fedsla_val_gain']:+.6f} positive={r['positive_seed_count']}/{r['seed_count']} adapter_delta={r['mean_adapter_val_gain_delta']:+.6f} drift={r['mean_core_relative_drift']:.4g} pass={r['scenario_pass']}")
    print(f'\nDECISION: {decision}'); print(f"NEXT: {payload['next_action']}"); print(f'Saved to: {out}')
if __name__=='__main__': main()
