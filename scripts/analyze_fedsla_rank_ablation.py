#!/usr/bin/env python3
from __future__ import annotations
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import argparse, json
from collections import defaultdict
from pathlib import Path
from statistics import mean
import matplotlib.pyplot as plt
from scripts.fedsla_strengthening_utils import discover,load_run,choose_unique,sd,write_csv

def group(patterns,rank,label):
    rs=choose_unique([load_run(p) for p in discover(patterns)])
    if not rs:raise RuntimeError(f'No runs for {label}')
    for r in rs:r['rank']=rank;r['label']=label
    return rs

def params(rank):return 0 if rank==0 else 2*rank*(5+64)
def main():
    p=argparse.ArgumentParser();
    for x in ['rank0','rank1','rank2','rank4']:p.add_argument('--'+x,nargs='+',required=True)
    p.add_argument('--full',nargs='+');p.add_argument('--output-dir',default='results/fedsla_rank_ablation_analysis');a=p.parse_args()
    groups=[group(a.rank0,0,'Rank-0 / Prox-Core'),group(a.rank1,1,'Rank-1'),group(a.rank2,2,'Rank-2'),group(a.rank4,4,'Rank-4')]
    if a.full:groups.append(group(a.full,-1,'Full Adapter (capacity reference)'))
    rows=[]
    for gs in groups:
      for scenario in sorted(set(r['scenario'] for r in gs)):
        x=[r for r in gs if r['scenario']==scenario]; rank=x[0]['rank']; pp=params(rank) if rank>=0 else 640
        rows.append({'scenario':scenario,'rank':'Full' if rank<0 else rank,'method':x[0]['label'],'seed_count':len(x),'private_adapter_params':pp,
          'mean_selected_val_macro_f1':mean(r['val'] for r in x),'std_selected_val_macro_f1':sd([r['val'] for r in x]),
          'mean_test_macro_f1':mean(r['test'] for r in x),'std_test_macro_f1':sd([r['test'] for r in x]),
          'mean_worst_test_macro_f1':mean(r['worst'] for r in x),'mean_selected_round':mean(r['selected_round'] for r in x)})
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True);write_csv(out/'fedsla_rank_ablation_summary.csv',rows)
    decisions={}
    for scenario in sorted(set(r['scenario'] for r in rows)):
      sr=[r for r in rows if r['scenario']==scenario and r['rank']!='Full']; by={int(r['rank']):r for r in sr}
      best_hi=max(by[r]['mean_selected_val_macro_f1'] for r in by if r>1)
      gap=best_hi-by[1]['mean_selected_val_macro_f1']; gain0=by[1]['mean_selected_val_macro_f1']-by[0]['mean_selected_val_macro_f1']
      decisions[scenario]={'rank1_minus_rank0_val':gain0,'best_higher_rank_minus_rank1_val':gap,'rank1_parameter_count':138,
        'supported':bool(gain0>0 and gap<=.005)}
      pr=sorted([r for r in rows if r['scenario']==scenario],key=lambda r:r['private_adapter_params'])
      plt.figure(figsize=(6,4));plt.errorbar([r['private_adapter_params'] for r in pr],[r['mean_test_macro_f1'] for r in pr],yerr=[r['std_test_macro_f1'] for r in pr],marker='o',capsize=4)
      for r in pr:plt.annotate(str(r['rank']),(r['private_adapter_params'],r['mean_test_macro_f1']))
      plt.xlabel('Private adapter parameters');plt.ylabel('Test Macro-F1');plt.title(f'Rank–performance trade-off: {scenario}');plt.tight_layout();plt.savefig(out/f'rank_tradeoff_{scenario}.png',dpi=220);plt.close()
    decision='RANK1_PARETO_SUPPORTED' if all(v['supported'] for v in decisions.values()) else 'RANK1_CAPACITY_LIMITED'
    payload={'decision':decision,'rule':'rank1 improves rank0 and is within 0.005 validation Macro-F1 of the best higher rank in each scenario','scenarios':decisions}
    (out/'fedsla_rank_ablation_decision.json').write_text(json.dumps(payload,indent=2));print(json.dumps(payload,indent=2));print('Saved to',out)
if __name__=='__main__':main()
