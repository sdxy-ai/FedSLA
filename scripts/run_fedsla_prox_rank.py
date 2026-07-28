#!/usr/bin/env python3
"""FedSLA-XN with shared-core proximal stabilization and configurable low-rank adapter.

This is an ablation runner. It preserves the frozen FedSLA-XN training path and
changes only adapter_rank while applying the same proximal penalty used by the
final FedSLA-Prox implementation.
"""
from __future__ import annotations
import argparse, csv, importlib.util, json, math, sys
from pathlib import Path
from typing import Dict
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = ROOT / 'scripts' / 'run_fedsla_xn.py'
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from scripts.fedsla_prox_utils import clone_state, differentiable_prox_squared, resolve_shared_parameters, squared_state_distance, state_l2_norm

def load_base():
    spec=importlib.util.spec_from_file_location('_fedsla_prox_rank_base', BASE_PATH)
    if spec is None or spec.loader is None: raise RuntimeError(f'Cannot load {BASE_PATH}')
    mod=importlib.util.module_from_spec(spec); sys.modules[spec.name]=mod; spec.loader.exec_module(mod); return mod
base=load_base(); ORIGINAL_TRAIN_BASE=base.train_base

def append_csv(path:Path,row:Dict[str,object]):
    path.parent.mkdir(parents=True,exist_ok=True); header=not path.exists()
    with path.open('a',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(row));
        if header: wr.writeheader()
        wr.writerow(row)

def client_count(s): return {'webkb3':3,'twitch6':6,'mix6':6,'mix10':10}[s]

def private_adapter_params(args): return int(args.num_layers*args.adapter_rank*(args.order_count+args.hidden_dim))

class Trainer:
    def __init__(self,args): self.args=args; self.call=0; self.n=client_count(args.scenario); self.out=Path(args.result_root)/args.exp_name
    def __call__(self,model,data,train_mask,args):
        rnd=self.call//self.n; cid=self.call%self.n; self.call+=1
        anchor=clone_state(model.shared_state()); anchor_norm=state_l2_norm(anchor)
        task=float('nan'); psq=0.0; obj=float('nan')
        if float(args.prox_mu)==0.0:
            ORIGINAL_TRAIN_BASE(model,data,train_mask,args)
        else:
            model.set_train_scope('base'); shared=resolve_shared_parameters(model,anchor)
            trainable=[p for p in model.parameters() if p.requires_grad]
            opt=torch.optim.Adam(trainable,lr=args.local_lr,weight_decay=args.weight_decay)
            model.train()
            try:
                for _ in range(args.local_epochs):
                    opt.zero_grad(set_to_none=True)
                    _,logits=model(data,gamma=0.0,effective_rank=0)
                    loss=F.cross_entropy(logits[train_mask],data.y[train_mask])
                    prox=differentiable_prox_squared(shared)
                    total=loss+0.5*float(args.prox_mu)*prox
                    if not bool(torch.isfinite(total)): raise FloatingPointError('non-finite objective')
                    total.backward(); opt.step()
                    task=float(loss.detach().cpu()); psq=float(prox.detach().cpu()); obj=float(total.detach().cpu())
            finally: model.set_train_scope('all')
        updated=clone_state(model.shared_state()); d2=squared_state_distance(updated,anchor); dl2=math.sqrt(max(0.0,d2))
        append_csv(self.out/'prox_diagnostics.csv',{
            'round':rnd,'client_id':cid,'scenario':args.scenario,'seed':args.seed,'adapter_rank':args.adapter_rank,
            'prox_mu':args.prox_mu,'local_epochs':args.local_epochs,'shared_core_params':sum(v.numel() for v in anchor.values()),
            'anchor_l2':anchor_norm,'core_drift_l2':dl2,'core_relative_drift':dl2/max(anchor_norm,1e-12),
            'final_task_loss':task,'final_prox_squared':psq,'final_prox_penalty':0.5*float(args.prox_mu)*psq,
            'final_objective':obj,'delegated_exact_base':int(float(args.prox_mu)==0.0)})

def parser():
    p=argparse.ArgumentParser()
    p.add_argument('--exp-name',required=True); p.add_argument('--result-root',default='./results'); p.add_argument('--data-root',default='./data/fedsla_xn')
    p.add_argument('--scenario',choices=['webkb3','twitch6','mix6','mix10'],required=True); p.add_argument('--seed',type=int,default=0); p.add_argument('--rounds',type=int,default=200)
    p.add_argument('--use-cuda',type=int,default=1); p.add_argument('--gpu',type=int,default=0); p.add_argument('--force',type=int,default=0)
    p.add_argument('--hidden-dim',type=int,default=64); p.add_argument('--num-layers',type=int,default=2); p.add_argument('--order-count',type=int,default=5); p.add_argument('--dropout',type=float,default=.5)
    p.add_argument('--local-epochs',type=int,default=5); p.add_argument('--local-lr',type=float,default=.01); p.add_argument('--weight-decay',type=float,default=5e-4)
    p.add_argument('--adapter-rank',type=int,required=True); p.add_argument('--adapter-epochs',type=int,default=2); p.add_argument('--adapter-lr',type=float,default=.01)
    p.add_argument('--adapter-weight-decay',type=float,default=1e-4); p.add_argument('--adapter-train-gamma',type=float,default=1.0); p.add_argument('--prox-mu',type=float,required=True)
    p.add_argument('--train-ratio',type=float,default=.30); p.add_argument('--calibration-ratio',type=float,default=.10); p.add_argument('--val-ratio',type=float,default=.20); p.add_argument('--test-ratio',type=float,default=.40); p.add_argument('--hetero-threshold',type=float,default=.50)
    return p

def rewrite(args):
    out=Path(args.result_root)/args.exp_name
    meta={'method':'fedsla_prox_rank','base_method':'always','scenario':args.scenario,'seed':args.seed,'rounds':args.rounds,'prox_mu':args.prox_mu,
          'adapter_rank':args.adapter_rank,'private_adapter_params':private_adapter_params(args),'shared_core_params':8330,'prox_scope':'shared_chebyshev_core_only','output':str(out)}
    cp=out/'config.json'; x=json.loads(cp.read_text()); x.update(meta); cp.write_text(json.dumps(x,indent=2,sort_keys=True))
    (out/'run_complete.json').write_text(json.dumps(meta,indent=2,sort_keys=True))
    c=out/'client_metrics.csv'
    if c.is_file():
        with c.open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
        if rows:
            for r in rows:
                if 'method' in r: r['method']='fedsla_prox_rank'
                if 'effective_adapter_params' in r: r['effective_adapter_params']=str(private_adapter_params(args))
                if 'private_trainable_adapter_params' in r: r['private_trainable_adapter_params']=str(private_adapter_params(args))
            with c.open('w',newline='',encoding='utf-8') as f: wr=csv.DictWriter(f,fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)

def main():
    args=parser().parse_args()
    if not 1<=args.adapter_rank<=args.order_count: raise ValueError('adapter_rank must be in [1, order_count]')
    if args.prox_mu<0: raise ValueError('prox_mu must be non-negative')
    args.use_cuda=bool(args.use_cuda); args.force=bool(args.force); args.method='always'
    args.gamma_candidates=f'0,{args.adapter_train_gamma:g}'; args.rank_candidates=f'0,{args.adapter_rank}'
    args.rc_delta=.05; args.rc_min_gain=0.; args.bootstrap_samples=1000; args.loss_clip=2.; args.require_non_degrading_f1=True; args.f1_tolerance=0.
    args.fedscope_probe=False; args.fedscope_every=2; args.fedscope_bands=8; args.fedscope_degree=12; args.fedscope_structure_probes=8
    tr=Trainer(args); base.train_base=tr
    try: base.run(args)
    finally: base.train_base=ORIGINAL_TRAIN_BASE
    rewrite(args); print(f'[FEDSLA-PROX-RANK DONE] rank={args.adapter_rank} mu={args.prox_mu:g}')
if __name__=='__main__': main()
