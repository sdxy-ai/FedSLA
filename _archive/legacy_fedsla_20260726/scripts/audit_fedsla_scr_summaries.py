#!/usr/bin/env python3
from __future__ import annotations
import argparse, importlib.util, json, sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from scripts.fedsla_scr_utils import build_spectral_route,spectral_summary,route_statistics

def load_base():
    spec=importlib.util.spec_from_file_location('_scr_audit_base',ROOT/'scripts/run_fedsla_xn.py'); m=importlib.util.module_from_spec(spec); sys.modules[spec.name]=m; spec.loader.exec_module(m); return m

def main():
    p=argparse.ArgumentParser(); p.add_argument('--scenario',choices=['mix6','mix10','webkb3','twitch6'],required=True); p.add_argument('--seed',type=int,default=0)
    p.add_argument('--degree',type=int,default=16); p.add_argument('--bands',type=int,default=8); p.add_argument('--probes',type=int,default=8)
    p.add_argument('--temperature',type=float,default=.05); p.add_argument('--topk',type=int,default=3); p.add_argument('--mix',type=float,default=.5)
    p.add_argument('--output',default='results/fedsla_scr_summary_audit.json'); a=p.parse_args(); base=load_base()
    graphs=base.build_scenario_clients(a.scenario,data_root='./data/fedsla_xn',seed=a.seed,train_ratio=.3,calibration_ratio=.1,val_ratio=.2,test_ratio=.4)
    summaries=[spectral_summary(g.data,degree=a.degree,bands=a.bands,probes=a.probes,seed=20260726+g.client_id*1009) for g in graphs]
    hist=torch.stack([s['histogram'] for s in summaries]); r=build_spectral_route(hist,[g.train_count for g in graphs],temperature=a.temperature,topk=a.topk,mix_strength=a.mix)
    mask=~torch.eye(len(graphs),dtype=torch.bool); rows=[]
    for i,g in enumerate(graphs):
        stats=route_statistics(r['mixed_route'],i); same=sum(float(r['mixed_route'][i,j]) for j,h in enumerate(graphs) if (g.homophily<.5)==(h.homophily<.5))
        row={'client_id':i,'dataset':g.dataset_name,'homophily_diagnostic':g.homophily,'entropy':summaries[i]['entropy'],'centroid':summaries[i]['centroid'],
             'low_mass':summaries[i]['low_mass'],'high_mass':summaries[i]['high_mass'],'histogram':summaries[i]['histogram'].tolist(),
             'route':r['mixed_route'][i].tolist(),'same_regime_mass_diagnostic':same,**stats}; rows.append(row)
    result={'scenario':a.scenario,'seed':a.seed,'temperature':a.temperature,'topk':a.topk,'mix':a.mix,'mean_pairwise_jsd':float(r['jsd'][mask].mean()),'rows':rows}
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(f"scenario={a.scenario} mean_pairwise_jsd={result['mean_pairwise_jsd']:.6f}")
    for x in rows: print(f"{x['dataset']:12s} centroid={x['centroid']:.3f} high={x['high_mass']:.3f} self={x['self_weight']:.3f} neff={x['effective_neighbors']:.2f} same={x['same_regime_mass_diagnostic']:.3f}")
    print(f'Saved: {out}')
if __name__=='__main__': main()
