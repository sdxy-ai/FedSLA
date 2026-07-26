#!/usr/bin/env python3
import argparse,glob,json
from pathlib import Path
import pandas as pd
p=argparse.ArgumentParser(); p.add_argument('patterns',nargs='+'); p.add_argument('--output-dir',default='results/fedsla_scr_safety_analysis'); p.add_argument('--last-rounds',type=int,default=20); a=p.parse_args()
roots=set(); [roots.update(Path(x).resolve() for x in glob.glob(pattern) if Path(x).is_dir()) for pattern in a.patterns]
seed_rows=[]; client_rows=[]
for root in sorted(roots):
 if not (root/'gate_decisions.csv').is_file(): continue
 cfg=json.loads((root/'config.json').read_text()); gates=pd.read_csv(root/'gate_decisions.csv'); metrics=pd.read_csv(root/'metrics.csv'); best=int(metrics.sort_values(['mean_val_macro_f1','round'],ascending=[False,True]).iloc[0]['round'])
 window=gates[gates['round']>=max(0,best-a.last_rounds+1)]; eligible=window[window.decision.isin(['safe_accept','safe_reject'])]; accepted=eligible[eligible.accepted==1]; rejected=eligible[eligible.accepted==0]
 seed_rows.append({'scenario':cfg['scenario'],'seed':cfg['seed'],'selected_round':best,'eligible_decisions':len(eligible),'accept_rate':len(accepted)/len(eligible) if len(eligible) else 0,
 'false_accept_rate_diagnostic':(accepted.candidate_test_macro_f1_gain_diagnostic<0).mean() if len(accepted) else 0,'false_reject_rate_diagnostic':(rejected.candidate_test_macro_f1_gain_diagnostic>0).mean() if len(rejected) else 0,
 'mean_accepted_test_gain_diagnostic':accepted.candidate_test_macro_f1_gain_diagnostic.mean() if len(accepted) else 0,'mean_rejected_test_gain_diagnostic':rejected.candidate_test_macro_f1_gain_diagnostic.mean() if len(rejected) else 0,'mean_lcb':eligible.calibration_lcb.mean() if len(eligible) else 0})
 for cid,g in eligible.groupby('client_id'):
  acc=g[g.accepted==1]; client_rows.append({'scenario':cfg['scenario'],'seed':cfg['seed'],'client_id':cid,'dataset':g.dataset.iloc[0],'decision_count':len(g),'accept_rate':g.accepted.mean(),'false_accept_rate_diagnostic':(acc.candidate_test_macro_f1_gain_diagnostic<0).mean() if len(acc) else 0,'mean_test_gain_diagnostic':g.candidate_test_macro_f1_gain_diagnostic.mean()})
if not seed_rows: raise SystemExit('No gate logs')
seed=pd.DataFrame(seed_rows); clients=pd.DataFrame(client_rows); summary=seed.groupby('scenario',as_index=False).mean(numeric_only=True); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
seed.to_csv(out/'fedsla_scr_safety_seed.csv',index=False); clients.to_csv(out/'fedsla_scr_safety_client.csv',index=False); summary.to_csv(out/'fedsla_scr_safety_summary.csv',index=False); print(summary.to_string(index=False)); print(f'Saved to: {out}')
