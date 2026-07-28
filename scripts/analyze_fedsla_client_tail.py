#!/usr/bin/env python3
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
import numpy as np
import matplotlib.pyplot as plt
from scripts.fedsla_strengthening_utils import discover,load_run,choose_unique,write_csv

def main():
 p=argparse.ArgumentParser();p.add_argument('--prox',nargs='+',required=True);p.add_argument('--fedsla',nargs='+',required=True);p.add_argument('--output-dir',default='results/fedsla_client_tail_analysis');a=p.parse_args()
 ps=choose_unique([load_run(x) for x in discover(a.prox)]);xs=choose_unique([load_run(x) for x in discover(a.fedsla)]);xi={(r['scenario'],r['seed']):r for r in xs}
 detail=[]
 for pr in ps:
  k=(pr['scenario'],pr['seed']);
  if k not in xi:continue
  br=xi[k];pc={int(x['client_id']):x for x in pr['clients']};bc={int(x['client_id']):x for x in br['clients']}
  for cid in sorted(set(pc)&set(bc)):
   pv=float(pc[cid]['test_macro_f1']);bv=float(bc[cid]['test_macro_f1']);detail.append({'scenario':k[0],'seed':k[1],'client_id':cid,'dataset':pc[cid]['dataset'],'prox_test_macro_f1':pv,'fedsla_test_macro_f1':bv,'gain':pv-bv})
 out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True);write_csv(out/'client_tail_detail.csv',detail)
 datasets=[]
 by=defaultdict(list)
 for r in detail:by[(r['scenario'],r['client_id'],r['dataset'])].append(r['gain'])
 for k,v in sorted(by.items()):datasets.append({'scenario':k[0],'client_id':k[1],'dataset':k[2],'seed_count':len(v),'mean_gain':mean(v),'min_gain':min(v),'positive_seed_rate':sum(x>0 for x in v)/len(v)})
 write_csv(out/'client_tail_by_dataset.csv',datasets)
 scenarios=[]
 for s in sorted(set(r['scenario'] for r in detail)):
  vals=np.asarray([r['gain'] for r in detail if r['scenario']==s]);q25=float(np.quantile(vals,.25));bottom=vals[vals<=q25]
  scenarios.append({'scenario':s,'observation_count':len(vals),'mean_gain':float(vals.mean()),'median_gain':float(np.median(vals)),'q25_gain':q25,'bottom_quartile_mean_gain':float(bottom.mean()),'minimum_gain':float(vals.min()),'positive_rate':float((vals>0).mean())})
  ds=[r for r in datasets if r['scenario']==s];plt.figure(figsize=(7,4));plt.bar([r['dataset'] for r in ds],[r['mean_gain'] for r in ds]);plt.axhline(0,linewidth=1);plt.xticks(rotation=45,ha='right');plt.ylabel('Mean paired Macro-F1 gain');plt.title(f'Client-level gains: {s}');plt.tight_layout();plt.savefig(out/f'client_gain_{s}.png',dpi=220);plt.close()
 write_csv(out/'client_tail_summary.csv',scenarios);print(scenarios);print('Saved to',out)
if __name__=='__main__':main()
