#!/usr/bin/env python3
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import argparse,json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from scripts.fedsla_strengthening_utils import discover,load_run,choose_unique,sd,write_csv,bootstrap

def G(patterns,label):
 rs=choose_unique([load_run(x) for x in discover(patterns)]);rs=[r for r in rs if r['scenario']=='twitch6']
 if not rs:raise RuntimeError('No '+label)
 for r in rs:r['label']=label
 return rs

def main():
 p=argparse.ArgumentParser();p.add_argument('--prox',nargs='+',required=True);p.add_argument('--fedsla',nargs='+',required=True);p.add_argument('--shared',nargs='+');p.add_argument('--local',nargs='+');p.add_argument('--full',nargs='+');p.add_argument('--output-dir',default='results/fedsla_twitch_final_analysis');a=p.parse_args()
 groups=[G(a.prox,'FedSLA-XN (Prox)'),G(a.fedsla,'w/o Prox')]
 for pats,label in [(a.shared,'Shared-Cheb'),(a.local,'Local'),(a.full,'Full Adapter')]:
  if pats:groups.append(G(pats,label))
 summary=[]
 for gs in groups:summary.append({'scenario':'twitch6','method':gs[0]['label'],'seed_count':len(gs),'mean_test_macro_f1':mean(r['test'] for r in gs),'std_test_macro_f1':sd([r['test'] for r in gs]),'mean_worst_test_macro_f1':mean(r['worst'] for r in gs),'mean_selected_round':mean(r['selected_round'] for r in gs)})
 prox={(r['seed']):r for r in groups[0]};base={(r['seed']):r for r in groups[1]};seeds=sorted(set(prox)&set(base));g=[prox[s]['test']-base[s]['test'] for s in seeds];wg=[prox[s]['worst']-base[s]['worst'] for s in seeds];lo,hi=bootstrap(g)
 comp=[{'comparison':'FedSLA-XN(Prox)-w/o Prox','seed_count':len(seeds),'mean_gain':mean(g),'positive_seed_count':sum(x>0 for x in g),'ci95_low':lo,'ci95_high':hi,'mean_worst_gain':mean(wg),'positive_worst_seed_count':sum(x>0 for x in wg)}]
 out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True);write_csv(out/'twitch_method_summary.csv',summary);write_csv(out/'twitch_paired_comparison.csv',comp);print(summary);print(comp);print('Saved to',out)
if __name__=='__main__':main()
