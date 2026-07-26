#!/usr/bin/env python3
import argparse,subprocess
from pathlib import Path
import pandas as pd
p=argparse.ArgumentParser(); p.add_argument('--scenario',default='mix6'); p.add_argument('--seed',type=int,default=0); p.add_argument('--rounds',type=int,default=2); a=p.parse_args()
base_exp=f'scr_lockstep_base_{a.scenario}_{a.rounds}r_seed_{a.seed}'; prefix='scr_lockstep_candidate'
subprocess.run(['python','scripts/run_fedsla_xn.py','--exp-name',base_exp,'--scenario',a.scenario,'--method','always','--seed',str(a.seed),'--rounds',str(a.rounds),'--use-cuda','0','--adapter-rank','1','--adapter-epochs','2','--adapter-train-gamma','1','--gamma-candidates','0,1','--force','1'],check=True)
subprocess.run(['env','GPU=0','USE_CUDA=0',f'SCENARIO={a.scenario}',f'SEED={a.seed}',f'ROUNDS={a.rounds}','SCR_MIX=0','SPECTRAL_TEMP=.05','SPECTRAL_TOPK=3','GATE_ENABLED=1',f'PREFIX={prefix}','FORCE=1','bash','scripts/run_fedsla_scr_one.sh'],check=True)
scr=list(Path('results').glob(f'{prefix}_{a.scenario}_mix0_*_{a.rounds}r_seed_{a.seed}')); assert len(scr)==1,scr
left=pd.read_csv(Path('results')/base_exp/'metrics.csv'); right=pd.read_csv(scr[0]/'metrics.csv'); cols=['round','mean_val_macro_f1','mean_test_macro_f1','worst_test_macro_f1']; diff=(left[cols]-right[cols]).abs().to_numpy().max(); print(f'max_metric_diff={diff:.9g}'); assert diff==0; print('[LOCKSTEP PASS]')
