#!/usr/bin/env python3
from __future__ import annotations
import argparse,csv,glob,json,random
from collections import defaultdict
from pathlib import Path
from statistics import mean,stdev

def read(p):
 with Path(p).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def discover(patterns,legacy=False):
 out=set()
 for pattern in patterns:
  for raw in glob.glob(pattern):
   p=Path(raw)
   if p.is_dir() and all((p/x).is_file() for x in ['config.json','metrics.csv']) and (legacy or (p/'run_complete.json').is_file()):out.add(p.resolve())
 return sorted(out)
def load(patterns,prox=False,legacy=False):
 out={}
 for p in discover(patterns,legacy):
  c=json.loads((p/'config.json').read_text()); method=str(c.get('method'))
  if prox and method!='fedsla_prox':continue
  if not prox and method!='always':continue
  rows=read(p/'metrics.csv'); sel=min(rows,key=lambda r:(-float(r['mean_val_macro_f1']),int(r['round'])))
  out[(str(c['scenario']),int(c['seed']))]={'val':float(sel['mean_val_macro_f1']),'test':float(sel['mean_test_macro_f1']),'worst':float(sel['worst_test_macro_f1']),'round':int(sel['round'])}
 return out
def sd(v):return stdev(v) if len(v)>1 else 0.0
def ci(values,n,seed):
 rng=random.Random(seed); means=[mean(rng.choice(values) for _ in values) for _ in range(n)];means.sort();return means[int(.025*n)],means[min(n-1,int(.975*n))]
def write(p,rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
p=argparse.ArgumentParser();p.add_argument('--prox',nargs='+',required=True);p.add_argument('--fedsla',nargs='+',required=True);p.add_argument('--bootstrap-samples',type=int,default=20000);p.add_argument('--bootstrap-seed',type=int,default=20260726);p.add_argument('--output-dir',default='results/fedsla_prox_final_analysis');a=p.parse_args()
x=load(a.prox,True);b_all=load(a.fedsla,False,True);b={k:b_all[k] for k in x if k in b_all}
if set(x)!=set(b):raise RuntimeError('paired keys differ')
seed_rows=[];groups=defaultdict(list)
for k in sorted(x):
 r={'scenario':k[0],'seed':k[1],'prox_test_macro_f1':x[k]['test'],'fedsla_test_macro_f1':b[k]['test'],'gain':x[k]['test']-b[k]['test'],'prox_worst':x[k]['worst'],'fedsla_worst':b[k]['worst'],'worst_gain':x[k]['worst']-b[k]['worst']};seed_rows.append(r);groups[k[0]].append(r)
summary=[];methods=[]
for s,rs in sorted(groups.items()):
 gains=[r['gain'] for r in rs];lo,hi=ci(gains,a.bootstrap_samples,a.bootstrap_seed+len(s));summary.append({'scenario':s,'comparison':'FedSLA-Prox - FedSLA-XN','seed_count':len(rs),'mean_gain':mean(gains),'std_gain':sd(gains),'positive_seed_count':sum(v>0 for v in gains),'ci95_low':lo,'ci95_high':hi,'mean_worst_gain':mean(r['worst_gain'] for r in rs),'positive_worst_seed_count':sum(r['worst_gain']>0 for r in rs)})
 for label,key in [('FedSLA-Prox','prox_test_macro_f1'),('FedSLA-XN','fedsla_test_macro_f1')]:methods.append({'scenario':s,'method':label,'seed_count':len(rs),'mean_test_macro_f1':mean(r[key] for r in rs),'std_test_macro_f1':sd([r[key] for r in rs]),'mean_worst_test_macro_f1':mean(r['prox_worst' if label=='FedSLA-Prox' else 'fedsla_worst'] for r in rs)})
out=Path(a.output_dir);write(out/'fedsla_prox_method_summary.csv',methods);write(out/'fedsla_prox_paired_comparison.csv',summary);write(out/'fedsla_prox_seed_paired.csv',seed_rows)
for r in summary:print(r)
