#!/usr/bin/env python3
import argparse,glob,json
from pathlib import Path
import numpy as np,pandas as pd

def load(patterns,label):
 roots=set(); [roots.update(Path(x).resolve() for x in glob.glob(p) if Path(x).is_dir()) for p in patterns]; out={}
 for root in roots:
  cfg=json.loads((root/'config.json').read_text()); m=pd.read_csv(root/'metrics.csv'); c=pd.read_csv(root/'client_metrics.csv'); best=m.sort_values(['mean_val_macro_f1','round'],ascending=[False,True]).iloc[0]; e=c[c['round']==int(best['round'])]
  out[(cfg['scenario'],int(cfg['seed']))]={'test':e.test_macro_f1.mean(),'worst':e.test_macro_f1.min(),'clients':e,'round':int(best['round']),'label':label}
 return out

def ci(values,n,seed):
 rng=np.random.default_rng(seed); v=np.asarray(values); e=np.array([rng.choice(v,len(v),replace=True).mean() for _ in range(n)]); return np.quantile(e,[.025,.975])
p=argparse.ArgumentParser(); p.add_argument('--scr',nargs='+',required=True); p.add_argument('--fedsla',nargs='+',required=True); p.add_argument('--ungated',nargs='+'); p.add_argument('--output-dir',default='results/fedsla_scr_final_analysis'); p.add_argument('--bootstrap-samples',type=int,default=20000); p.add_argument('--bootstrap-seed',type=int,default=20260726); a=p.parse_args()
groups={'FedSLA-SCR':load(a.scr,'FedSLA-SCR'),'FedSLA-XN':load(a.fedsla,'FedSLA-XN')};
if a.ungated: groups['SCR-Ungated']=load(a.ungated,'SCR-Ungated')
keys=set(groups['FedSLA-SCR']); [(_ for _ in ()).throw(RuntimeError(f'{k} keys differ')) for k,v in groups.items() if set(v)!=keys]
summary=[]
for label,index in groups.items():
 for s in sorted({k[0] for k in keys}):
  vals=[r['test'] for k,r in index.items() if k[0]==s]; worst=[r['worst'] for k,r in index.items() if k[0]==s]
  summary.append({'scenario':s,'method':label,'seed_count':len(vals),'mean_test_macro_f1':np.mean(vals),'std_test_macro_f1':np.std(vals,ddof=1) if len(vals)>1 else 0,'mean_worst_test_macro_f1':np.mean(worst),'std_worst_test_macro_f1':np.std(worst,ddof=1) if len(worst)>1 else 0})
comp=[]; seeds=[]; clients=[]
for baseline in [x for x in groups if x!='FedSLA-SCR']:
 for s in sorted({k[0] for k in keys}):
  gains=[]; wg=[]
  for key in sorted(k for k in keys if k[0]==s):
   x=groups['FedSLA-SCR'][key]; y=groups[baseline][key]; gains.append(x['test']-y['test']); wg.append(x['worst']-y['worst']); seeds.append({'scenario':s,'seed':key[1],'comparison':f'FedSLA-SCR - {baseline}','gain':x['test']-y['test'],'worst_gain':x['worst']-y['worst']})
   xc={int(r.client_id):r for _,r in x['clients'].iterrows()}; yc={int(r.client_id):r for _,r in y['clients'].iterrows()}
   for cid in xc: clients.append({'scenario':s,'seed':key[1],'client_id':cid,'dataset':xc[cid].dataset,'comparison':f'FedSLA-SCR - {baseline}','gain':xc[cid].test_macro_f1-yc[cid].test_macro_f1})
  lo,hi=ci(gains,a.bootstrap_samples,a.bootstrap_seed); comp.append({'scenario':s,'comparison':f'FedSLA-SCR - {baseline}','seed_count':len(gains),'mean_gain':np.mean(gains),'std_gain':np.std(gains,ddof=1) if len(gains)>1 else 0,'positive_seed_count':sum(g>0 for g in gains),'ci95_low':lo,'ci95_high':hi,'mean_worst_gain':np.mean(wg),'positive_worst_seed_count':sum(g>0 for g in wg)})
out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True); pd.DataFrame(summary).to_csv(out/'fedsla_scr_method_summary.csv',index=False); pd.DataFrame(comp).to_csv(out/'fedsla_scr_paired_comparison.csv',index=False); pd.DataFrame(seeds).to_csv(out/'fedsla_scr_seed_paired.csv',index=False); pd.DataFrame(clients).to_csv(out/'fedsla_scr_client_paired.csv',index=False); print(pd.DataFrame(summary).to_string(index=False)); print(pd.DataFrame(comp).to_string(index=False)); print(f'Saved to: {out}')
