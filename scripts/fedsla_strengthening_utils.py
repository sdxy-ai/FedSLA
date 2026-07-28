from __future__ import annotations
import csv, glob, json, math
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Sequence, Tuple
import numpy as np

def read_csv(p):
    with Path(p).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def discover(patterns):
    out=set()
    for pat in patterns:
        for x in glob.glob(pat,recursive=True):
            p=Path(x)
            if p.is_dir():out.add(p.resolve())
    return sorted(out)
def f(row,key,default=float('nan')):
    try:return float(row.get(key,default))
    except:return default
def load_run(path,horizon=None):
    path=Path(path); cp=path/'config.json'; mp=path/'metrics.csv'; ip=path/'client_metrics.csv'
    if not(cp.is_file() and mp.is_file() and ip.is_file()):raise RuntimeError(f'Incomplete {path}')
    cfg=json.loads(cp.read_text()); metrics=read_csv(mp); clients=read_csv(ip)
    if horizon is not None: metrics=[r for r in metrics if int(r['round'])<int(horizon)]
    if not metrics:raise RuntimeError(f'No metrics {path}')
    best=max(metrics,key=lambda r:(f(r,'mean_val_macro_f1'),-int(r['round']))); rnd=int(best['round'])
    end=[r for r in clients if int(r['round'])==rnd]
    if not end:raise RuntimeError(f'No clients at {rnd}: {path}')
    return {'path':str(path),'config':cfg,'scenario':str(cfg.get('scenario',best.get('scenario'))),'seed':int(cfg.get('seed',best.get('seed',0))),
      'rounds':int(cfg.get('rounds',len(metrics))),'selected_round':rnd,'val':f(best,'mean_val_macro_f1'),
      'test':mean(f(r,'test_macro_f1') for r in end),'worst':min(f(r,'test_macro_f1') for r in end),'clients':end}
def sd(xs):return stdev(xs) if len(xs)>1 else 0.0
def write_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    with path.open('w',newline='',encoding='utf-8') as f:wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def bootstrap(values,samples=20000,seed=20260726):
    a=np.asarray(values,float)
    if len(a)==0:return float('nan'),float('nan')
    rng=np.random.default_rng(seed); est=np.empty(samples)
    for i in range(samples):est[i]=rng.choice(a,size=len(a),replace=True).mean()
    return tuple(float(x) for x in np.quantile(est,[.025,.975]))
def choose_unique(runs):
    groups={}
    for r in runs:
        k=(r['scenario'],r['seed']); groups.setdefault(k,[]).append(r)
    out=[]
    for k,rs in groups.items():
        if len(rs)==1:out.append(rs[0]);continue
        rs=sorted(rs,key=lambda x:(('final' in x['path'].lower()),x['rounds']),reverse=True)
        if len(rs)>1 and (('final' in rs[0]['path'].lower())==('final' in rs[1]['path'].lower())) and rs[0]['rounds']==rs[1]['rounds']:
            raise RuntimeError(f'Duplicate runs for {k}: {[x["path"] for x in rs]}')
        out.append(rs[0])
    return sorted(out,key=lambda x:(x['scenario'],x['seed']))
