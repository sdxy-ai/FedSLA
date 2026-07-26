#!/usr/bin/env python3
"""FedSLA-SCR minimum: structure-spectral routing and local utility fallback."""
from __future__ import annotations
import argparse, csv, importlib.util, json, random, shutil, sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = ROOT/'scripts/run_fedsla_xn.py'
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.fedsla_scr_utils import TensorState, aggregate_states, build_spectral_route, clone_state, route_statistics, spectral_summary


def load_base():
    spec = importlib.util.spec_from_file_location('_fedsla_scr_base', BASE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(BASE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
base = load_base()

@dataclass
class RuntimeClient:
    graph: object
    state: TensorState
    incoming_global: TensorState
    incoming_candidate: TensorState


def append_csv(path: Path, row: Dict[str, object]):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = not path.exists()
    with path.open('a', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if header: writer.writeheader()
        writer.writerow(row)


def average(values: Iterable[float]) -> float:
    values=list(values)
    return float(sum(values)/len(values)) if values else 0.0


def seed_all(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True, warn_only=False)


def initialize_clients(graphs: Sequence, args):
    old=getattr(args,'method',None); args.method='always'
    try: base_clients, initial = base.initialize_runtime_clients(graphs,args)
    finally: args.method=old
    if initial is None: raise RuntimeError('missing shared core')
    clients=[RuntimeClient(r.graph,clone_state(r.state),clone_state(initial),clone_state(initial)) for r in base_clients]
    return clients, clone_state(initial)


def evaluate_core(model,data,mask,core,*,gamma,rank):
    model.load_shared_state(dict(core)); previous=bool(model.training); model.eval()
    with torch.no_grad():
        _,logits=model(data,gamma=gamma,effective_rank=rank)
        metrics=base.masked_metrics(logits,data.y,mask)
        losses=F.cross_entropy(logits[mask],data.y[mask],reduction='none')
    model.train(previous)
    return metrics,losses.detach().cpu()


def choose_core(model,data,cal_mask,test_mask,runtime,args,round_index):
    if args.scr_mix==0.0 or round_index==0:
        model.load_shared_state(runtime.incoming_global)
        return clone_state(runtime.incoming_global),{
            'decision':'degenerate_global','accepted':0,'calibration_lcb':0.0,
            'calibration_mean_loss_gain':0.0,'calibration_gain_std':0.0,'calibration_n':0,
            'global_calibration_macro_f1':float('nan'),'candidate_calibration_macro_f1':float('nan'),
            'candidate_test_macro_f1_gain_diagnostic':0.0,
        }
    gcal,gloss=evaluate_core(model,data,cal_mask,runtime.incoming_global,gamma=1.0,rank=1)
    ccal,closs=evaluate_core(model,data,cal_mask,runtime.incoming_candidate,gamma=1.0,rank=1)
    gtest,_=evaluate_core(model,data,test_mask,runtime.incoming_global,gamma=1.0,rank=1)
    ctest,_=evaluate_core(model,data,test_mask,runtime.incoming_candidate,gamma=1.0,rank=1)
    stats=base.paired_bootstrap_lcb(
        gloss-closs,delta=args.gate_delta,candidate_count=1,
        bootstrap_samples=args.gate_bootstrap_samples,clip=args.gate_loss_clip,
        seed=args.seed*1_000_003+runtime.graph.client_id*10_007+round_index*101+97,
    )
    if not args.gate_enabled:
        accepted=True; decision='ungated_candidate'
    elif round_index < args.gate_warmup:
        accepted=False; decision='warmup_global'
    else:
        accepted=(float(stats['lcb'])>args.gate_min_gain and
                  float(ccal['macro_f1'])+args.gate_f1_tolerance>=float(gcal['macro_f1']))
        decision='safe_accept' if accepted else 'safe_reject'
    selected=runtime.incoming_candidate if accepted else runtime.incoming_global
    model.load_shared_state(selected)
    return clone_state(selected),{
        'decision':decision,'accepted':int(accepted),'calibration_lcb':float(stats['lcb']),
        'calibration_mean_loss_gain':float(stats['mean']),'calibration_gain_std':float(stats['std']),
        'calibration_n':int(stats['n']),'global_calibration_macro_f1':float(gcal['macro_f1']),
        'candidate_calibration_macro_f1':float(ccal['macro_f1']),
        'candidate_test_macro_f1_gain_diagnostic':float(ctest['macro_f1']-gtest['macro_f1']),
    }


def run(args):
    args.method='fedsla_scr'; seed_all(args.seed)
    device=torch.device(f'cuda:{args.gpu}' if args.use_cuda and torch.cuda.is_available() else 'cpu')
    output=Path(args.result_root)/args.exp_name
    if output.exists():
        if args.force: shutil.rmtree(output)
        elif (output/'run_complete.json').is_file(): raise FileExistsError(output)
        else: raise RuntimeError(f'incomplete output: {output}')
    output.mkdir(parents=True)
    (output/'config.json').write_text(json.dumps(vars(args),indent=2,sort_keys=True),encoding='utf-8')
    graphs=base.build_scenario_clients(args.scenario,data_root=args.data_root,seed=args.seed,
        train_ratio=args.train_ratio,calibration_ratio=args.calibration_ratio,val_ratio=args.val_ratio,test_ratio=args.test_ratio)
    base.save_split_manifest(graphs,output/'split_manifest.json')
    clients,_=initialize_clients(graphs,args)

    summaries=[]
    for graph in graphs:
        summary=spectral_summary(graph.data,degree=args.spectral_degree,bands=args.spectral_bands,
                                 probes=args.spectral_probes,seed=args.spectral_seed+graph.client_id*1009)
        summaries.append(summary)
        append_csv(output/'spectral_summaries.csv',{
            'client_id':graph.client_id,'dataset':graph.dataset_name,'scenario':args.scenario,'seed':args.seed,
            'num_nodes':graph.data.num_nodes,'num_edges':graph.data.edge_index.size(1),
            'homophily_diagnostic':graph.homophily,'spectral_entropy':summary['entropy'],
            'spectral_centroid':summary['centroid'],'spectral_low_mass':summary['low_mass'],
            'spectral_high_mass':summary['high_mass'],'moments':json.dumps(summary['moments'].tolist()),
            'band_centers':json.dumps(summary['centers'].tolist()),'histogram':json.dumps(summary['histogram'].tolist()),
        })
    hist=torch.stack([s['histogram'] for s in summaries])
    counts=[float(g.train_count) for g in graphs]
    routing=build_spectral_route(hist,counts,temperature=args.spectral_temperature,topk=args.spectral_topk,mix_strength=args.scr_mix)
    mixed=routing['mixed_route']
    for i,g in enumerate(graphs):
        for j,h in enumerate(graphs):
            append_csv(output/'spectral_routes.csv',{
                'target_client_id':i,'target_dataset':g.dataset_name,'source_client_id':j,'source_dataset':h.dataset_name,
                'sample_prior':float(routing['prior'][j]),'spectral_jsd':float(routing['jsd'][i,j]),
                'spectral_compatibility':float(routing['compatibility'][i,j]),'route_weight':float(routing['route'][i,j]),
                'mixed_route_weight':float(mixed[i,j]),'is_self':int(i==j),
                'same_homophily_regime_diagnostic':int((g.homophily<args.hetero_threshold)==(h.homophily<args.hetero_threshold)),
            })
    print('='*80)
    print(f'FedSLA-SCR scenario={args.scenario} seed={args.seed} rounds={args.rounds} mix={args.scr_mix} temp={args.spectral_temperature} topk={args.spectral_topk} gate={int(args.gate_enabled)}')
    print('='*80)

    for round_index in range(args.rounds):
        uploads=[]; round_rows=[]; gate_rows=[]
        for runtime in clients:
            graph=runtime.graph
            seed_all(args.seed*100003+round_index*1009+graph.client_id*17+53)
            model=base.model_for_client(graph,args,'lowrank').to(device)
            model.load_state_dict(runtime.state,strict=True)
            data=graph.data.to(device); train=graph.train_mask.to(device); cal=graph.calibration_mask.to(device)
            val=graph.val_mask.to(device); test=graph.test_mask.to(device)
            _,gate=choose_core(model,data,cal,test,runtime,args,round_index)
            gate_row={'round':round_index,'client_id':graph.client_id,'dataset':graph.dataset_name,
                      'scenario':args.scenario,'seed':args.seed,'scr_mix':args.scr_mix,
                      'spectral_temperature':args.spectral_temperature,'spectral_topk':args.spectral_topk,
                      'gate_enabled':int(args.gate_enabled),**gate}
            append_csv(output/'gate_decisions.csv',gate_row); gate_rows.append(gate_row)
            training_seed=args.seed*10_000_019+round_index*100_003+graph.client_id*1_009+701
            seed_all(training_seed); base.train_base(model,data,train,args); upload=model.shared_state()
            seed_all(training_seed+5_000_003); base.train_adapter(model,data,train,args)
            bval=base.evaluate_candidate(model,data,val,gamma=0,rank=0)
            pval=base.evaluate_candidate(model,data,val,gamma=1,rank=1)
            btest=base.evaluate_candidate(model,data,test,gamma=0,rank=0)
            ptest=base.evaluate_candidate(model,data,test,gamma=1,rank=1)
            runtime.state=base.cpu_state(model); uploads.append(upload)
            row={'round':round_index,'client_id':graph.client_id,'dataset':graph.dataset_name,'scenario':args.scenario,
                 'seed':args.seed,'method':'fedsla_scr','scr_mix':args.scr_mix,
                 'spectral_temperature':args.spectral_temperature,'spectral_topk':args.spectral_topk,
                 'gate_enabled':int(args.gate_enabled),'gate_accepted':gate['accepted'],
                 'gate_calibration_lcb':gate['calibration_lcb'],
                 'gate_test_gain_diagnostic':gate['candidate_test_macro_f1_gain_diagnostic'],
                 'homophily':graph.homophily,'train_count':int(train.sum()),'selected_rank':1,'selected_gamma':1.0,
                 'effective_adapter_params':model.effective_adapter_parameter_count(1),
                 'shared_core_params':sum(v.numel() for v in upload.values()),'upload_params':sum(v.numel() for v in upload.values()),
                 'base_val_macro_f1':bval['macro_f1'],'val_macro_f1':pval['macro_f1'],
                 'val_macro_f1_gain':pval['macro_f1']-bval['macro_f1'],'base_test_macro_f1':btest['macro_f1'],
                 'test_macro_f1':ptest['macro_f1'],'test_macro_f1_gain':ptest['macro_f1']-btest['macro_f1'],
                 'test_accuracy':ptest['accuracy']}
            append_csv(output/'client_metrics.csv',row); round_rows.append(row)
            model.cpu(); graph.data=data.cpu(); del model,data
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        global_state=base.weighted_average_states(uploads,counts)
        candidates=[aggregate_states(uploads,mixed[i]) for i in range(len(clients))]
        for i,runtime in enumerate(clients):
            runtime.incoming_global=clone_state(global_state)
            runtime.incoming_candidate=clone_state(candidates[i])
        accepted=[r for r in gate_rows if r['accepted']==1]; rejected=[r for r in gate_rows if r['accepted']==0]
        false_accept=[r for r in accepted if r['candidate_test_macro_f1_gain_diagnostic']<0]
        false_reject=[r for r in rejected if r['decision']=='safe_reject' and r['candidate_test_macro_f1_gain_diagnostic']>0]
        stats=[route_statistics(mixed,i) for i in range(len(clients))]
        summary={'round':round_index,'scenario':args.scenario,'seed':args.seed,'method':'fedsla_scr',
                 'scr_mix':args.scr_mix,'spectral_temperature':args.spectral_temperature,
                 'spectral_topk':args.spectral_topk,'gate_enabled':int(args.gate_enabled),
                 'mean_val_macro_f1':average(r['val_macro_f1'] for r in round_rows),
                 'mean_test_macro_f1':average(r['test_macro_f1'] for r in round_rows),
                 'worst_test_macro_f1':min(r['test_macro_f1'] for r in round_rows),
                 'mean_client_adapter_gain':average(r['test_macro_f1_gain'] for r in round_rows),
                 'gate_accept_rate':average(r['accepted'] for r in gate_rows),
                 'mean_gate_lcb':average(r['calibration_lcb'] for r in gate_rows),
                 'mean_candidate_test_gain_diagnostic':average(r['candidate_test_macro_f1_gain_diagnostic'] for r in gate_rows),
                 'false_accept_rate_diagnostic':len(false_accept)/len(accepted) if accepted else 0.0,
                 'false_reject_rate_diagnostic':len(false_reject)/len(rejected) if rejected else 0.0,
                 'mean_self_weight':average(s['self_weight'] for s in stats),
                 'mean_effective_neighbors':average(s['effective_neighbors'] for s in stats),
                 'mean_route_entropy':average(s['normalized_entropy'] for s in stats),
                 'mean_positive_edge_count':average(s['positive_edge_count'] for s in stats)}
        append_csv(output/'metrics.csv',summary)
        print(f"round={round_index:03d} val={summary['mean_val_macro_f1']:.4f} test={summary['mean_test_macro_f1']:.4f} worst={summary['worst_test_macro_f1']:.4f} gate={summary['gate_accept_rate']:.3f}")
    (output/'run_complete.json').write_text(json.dumps({'status':'PASS','method':'fedsla_scr','scenario':args.scenario,
        'seed':args.seed,'rounds':args.rounds,'scr_mix':args.scr_mix,'spectral_temperature':args.spectral_temperature,
        'spectral_topk':args.spectral_topk,'gate_enabled':args.gate_enabled,'private_adapter_params':138,
        'shared_core_params':8330,'output':str(output)},indent=2),encoding='utf-8')
    print(f'[DONE] {output}')


def parser():
    p=argparse.ArgumentParser(); p.add_argument('--exp-name',required=True); p.add_argument('--result-root',default='./results')
    p.add_argument('--data-root',default='./data/fedsla_xn'); p.add_argument('--scenario',choices=['webkb3','twitch6','mix6','mix10'],required=True)
    p.add_argument('--seed',type=int,default=0); p.add_argument('--rounds',type=int,default=30); p.add_argument('--use-cuda',type=int,default=1)
    p.add_argument('--gpu',type=int,default=0); p.add_argument('--force',type=int,default=0); p.add_argument('--hidden-dim',type=int,default=64)
    p.add_argument('--num-layers',type=int,default=2); p.add_argument('--order-count',type=int,default=5); p.add_argument('--dropout',type=float,default=.5)
    p.add_argument('--local-epochs',type=int,default=5); p.add_argument('--local-lr',type=float,default=.01); p.add_argument('--weight-decay',type=float,default=5e-4)
    p.add_argument('--adapter-rank',type=int,default=1); p.add_argument('--adapter-epochs',type=int,default=2); p.add_argument('--adapter-lr',type=float,default=.01)
    p.add_argument('--adapter-weight-decay',type=float,default=1e-4); p.add_argument('--adapter-train-gamma',type=float,default=1.0); p.add_argument('--adapter-gamma',type=float,default=1.0)
    p.add_argument('--spectral-degree',type=int,default=16); p.add_argument('--spectral-bands',type=int,default=8); p.add_argument('--spectral-probes',type=int,default=8)
    p.add_argument('--spectral-seed',type=int,default=20260726); p.add_argument('--spectral-temperature',type=float,default=.05); p.add_argument('--spectral-topk',type=int,default=3)
    p.add_argument('--scr-mix',type=float,default=.5); p.add_argument('--gate-enabled',type=int,default=1); p.add_argument('--gate-warmup',type=int,default=5)
    p.add_argument('--gate-delta',type=float,default=.05); p.add_argument('--gate-min-gain',type=float,default=0); p.add_argument('--gate-bootstrap-samples',type=int,default=1000)
    p.add_argument('--gate-loss-clip',type=float,default=2); p.add_argument('--gate-f1-tolerance',type=float,default=0)
    p.add_argument('--train-ratio',type=float,default=.30); p.add_argument('--calibration-ratio',type=float,default=.10); p.add_argument('--val-ratio',type=float,default=.20)
    p.add_argument('--test-ratio',type=float,default=.40); p.add_argument('--hetero-threshold',type=float,default=.50)
    return p

if __name__=='__main__':
    a=parser().parse_args(); a.use_cuda=bool(a.use_cuda); a.force=bool(a.force); a.gate_enabled=bool(a.gate_enabled); a.method='fedsla_scr'
    a.gamma_candidates='0,1'; a.rank_candidates='0,1'; a.rc_delta=.05; a.rc_min_gain=0; a.bootstrap_samples=1000; a.loss_clip=2
    a.require_non_degrading_f1=True; a.f1_tolerance=0; a.fedscope_probe=False; a.fedscope_every=2; a.fedscope_bands=8; a.fedscope_degree=12; a.fedscope_structure_probes=8
    run(a)
