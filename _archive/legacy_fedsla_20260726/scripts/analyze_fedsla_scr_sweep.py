#!/usr/bin/env python3
import argparse,glob,json
from pathlib import Path
import pandas as pd
p=argparse.ArgumentParser(); p.add_argument('patterns',nargs='+'); p.add_argument('--output-dir',default='results/fedsla_scr_sweep_analysis'); a=p.parse_args()
roots=set(); [roots.update(Path(x).resolve() for x in glob.glob(pattern) if Path(x).is_dir()) for pattern in a.patterns]
rows=[]
for root in sorted(roots):
 if not (root/'run_complete.json').is_file(): continue
 cfg=json.loads((root/'config.json').read_text()); m=pd.read_csv(root/'metrics.csv'); best=m.sort_values(['mean_val_macro_f1','round'],ascending=[False,True]).iloc[0]
 rows.append({'run_dir':str(root),'scenario':cfg['scenario'],'seed':cfg['seed'],'scr_mix':cfg['scr_mix'],'spectral_temperature':cfg['spectral_temperature'],'spectral_topk':cfg['spectral_topk'],'gate_enabled':int(cfg['gate_enabled']),
 'selected_round':int(best['round']),'selected_val_macro_f1':best['mean_val_macro_f1'],'test_macro_f1_diagnostic':best['mean_test_macro_f1'],'worst_test_macro_f1_diagnostic':best['worst_test_macro_f1'],
 'gate_accept_rate':best['gate_accept_rate'],'false_accept_rate_diagnostic':best['false_accept_rate_diagnostic'],'mean_self_weight':best['mean_self_weight'],'mean_effective_neighbors':best['mean_effective_neighbors']})
if not rows: raise SystemExit('No complete FedSLA-SCR runs')
runs=pd.DataFrame(rows); keys=['scenario','scr_mix','spectral_temperature','spectral_topk','gate_enabled']
summary=runs.groupby(keys,as_index=False).agg(seed_count=('seed','count'),mean_selected_val_macro_f1=('selected_val_macro_f1','mean'),std_selected_val_macro_f1=('selected_val_macro_f1','std'),
 mean_test_macro_f1_diagnostic=('test_macro_f1_diagnostic','mean'),std_test_macro_f1_diagnostic=('test_macro_f1_diagnostic','std'),mean_worst_test_macro_f1_diagnostic=('worst_test_macro_f1_diagnostic','mean'),
 mean_selected_round=('selected_round','mean'),mean_gate_accept_rate=('gate_accept_rate','mean'),mean_false_accept_rate_diagnostic=('false_accept_rate_diagnostic','mean'),mean_self_weight=('mean_self_weight','mean'),mean_effective_neighbors=('mean_effective_neighbors','mean')).fillna(0)
selected=summary[summary.scr_mix>0].sort_values(['scenario','mean_selected_val_macro_f1','mean_false_accept_rate_diagnostic','scr_mix'],ascending=[True,False,True,True]).groupby('scenario',as_index=False).head(1)
out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True); runs.to_csv(out/'fedsla_scr_sweep_runs.csv',index=False); summary.to_csv(out/'fedsla_scr_sweep_summary.csv',index=False); selected.to_csv(out/'fedsla_scr_selected.csv',index=False)
print('\n=== FEDSLA-SCR SWEEP ==='); chosen=set(zip(selected.scenario,selected.scr_mix,selected.spectral_temperature,selected.spectral_topk,selected.gate_enabled))
for _,r in summary.iterrows():
 key=(r.scenario,r.scr_mix,r.spectral_temperature,r.spectral_topk,r.gate_enabled); print(f"{r.scenario:8s} mix={r.scr_mix:g} temp={r.spectral_temperature:g} topk={int(r.spectral_topk)} gate={int(r.gate_enabled)} n={int(r.seed_count)} val={r.mean_selected_val_macro_f1:.6f} test(diag)={r.mean_test_macro_f1_diagnostic:.6f} accept={r.mean_gate_accept_rate:.3f}"+('  <-- selected' if key in chosen else ''))
print(f'Saved to: {out}')
