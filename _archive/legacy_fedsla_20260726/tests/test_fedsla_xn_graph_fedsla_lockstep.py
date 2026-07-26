#!/usr/bin/env python3
"""CPU lockstep: alpha=0, lambda=0 equals frozen rank-1 FedSLA-XN always."""
from __future__ import annotations
import argparse, csv, importlib.util, sys
from pathlib import Path
from typing import Dict, List, Mapping
import torch

ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = ROOT/"scripts"/"run_fedsla_xn.py"
GRAPH_PATH = ROOT/"scripts"/"run_fedsla_xn_graph.py"
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None: raise RuntimeError(path)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module; spec.loader.exec_module(module); return module

base = load_module("_graph_lockstep_base", BASE_PATH)
graph_runner = load_module("_graph_lockstep_runner", GRAPH_PATH)
from scripts.pfedgraph_core_utils import build_personalized_aggregates, clone_state, cosine_similarity_matrix, infer_collaboration_graph, state_vectors


def compare_states(left: Mapping[str, torch.Tensor], right: Mapping[str, torch.Tensor], *, round_index, client_id, scope, rows):
    if set(left) != set(right): return False
    ok = True
    for name in sorted(left):
        a = left[name].detach().cpu(); b = right[name].detach().cpu(); passed = torch.equal(a, b)
        diff = (a.to(torch.float64)-b.to(torch.float64)).abs(); max_abs = float(diff.max()) if diff.numel() else 0.0
        rows.append({"round":round_index,"client_id":client_id,"scope":scope,"tensor":name,"max_abs_diff":max_abs,"status":"PASS" if passed else "FAIL"})
        ok = ok and passed
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="mix6"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--data-root", default="./data/fedsla_xn"); ap.add_argument("--output", default="results/fedsla_xn_graph_fedsla_lockstep.csv")
    ap.add_argument("--hidden-dim", type=int, default=64); ap.add_argument("--num-layers", type=int, default=2); ap.add_argument("--order-count", type=int, default=5)
    ap.add_argument("--dropout", type=float, default=0.5); ap.add_argument("--local-epochs", type=int, default=5); ap.add_argument("--local-lr", type=float, default=0.01)
    ap.add_argument("--weight-decay", type=float, default=5e-4); ap.add_argument("--adapter-rank", type=int, default=1); ap.add_argument("--adapter-epochs", type=int, default=2)
    ap.add_argument("--adapter-lr", type=float, default=0.01); ap.add_argument("--adapter-weight-decay", type=float, default=1e-4); ap.add_argument("--adapter-train-gamma", type=float, default=1.0)
    ap.add_argument("--adapter-gamma", type=float, default=1.0); ap.add_argument("--train-ratio", type=float, default=0.30); ap.add_argument("--calibration-ratio", type=float, default=0.10)
    ap.add_argument("--val-ratio", type=float, default=0.20); ap.add_argument("--test-ratio", type=float, default=0.40); ap.add_argument("--hetero-threshold", type=float, default=0.50)
    args = ap.parse_args()
    args.adapter_enabled=True; args.graph_alpha=0.0; args.graph_lambda=0.0; args.similarity_source="delta_initial"; args.use_cuda=False; args.gpu=0; args.force=False
    args.gamma_candidates="0,1"; args.rank_candidates="0,1"; args.rc_delta=0.05; args.rc_min_gain=0.0; args.bootstrap_samples=1000; args.loss_clip=2.0
    args.require_non_degrading_f1=True; args.f1_tolerance=0.0; args.fedscope_probe=False; args.fedscope_every=2; args.fedscope_bands=8; args.fedscope_degree=12; args.fedscope_structure_probes=8

    base.seed_everything(args.seed)
    graphs = base.build_scenario_clients(args.scenario, data_root=args.data_root, seed=args.seed, train_ratio=args.train_ratio, calibration_ratio=args.calibration_ratio, val_ratio=args.val_ratio, test_ratio=args.test_ratio)
    args.method="always"; originals, global_state = base.initialize_runtime_clients(graphs, args)
    if global_state is None: raise RuntimeError("Missing global state")
    args.method="fedsla_xn_graph"; candidates, initial_state = graph_runner.initialize_runtime_clients(graphs, args)
    for original, candidate in zip(originals, candidates):
        candidate.state=clone_state(original.state); candidate.incoming_core_state=clone_state(global_state)
    initial_state=clone_state(global_state); global_state=clone_state(global_state)
    counts=[float(g.train_count) for g in graphs]; rows=[]; overall=True

    for round_index in range(args.rounds):
        original_uploads=[]; candidate_uploads=[]; incoming=[]
        for original, candidate in zip(originals, candidates):
            graph=original.graph; cid=int(graph.client_id); construction_seed=args.seed*100003+round_index*1009+cid*17+53
            base.seed_everything(construction_seed); m1=base.model_for_client(graph,args,"lowrank"); m1.load_state_dict(original.state,strict=True); m1.load_shared_state(global_state)
            base.seed_everything(construction_seed); m2=base.model_for_client(graph,args,"lowrank"); m2.load_state_dict(candidate.state,strict=True); m2.load_shared_state(candidate.incoming_core_state); incoming.append(clone_state(candidate.incoming_core_state))
            train_seed=args.seed*10_000_019+round_index*100_003+cid*1_009+701
            base.seed_everything(train_seed); base.train_base(m1,graph.data,graph.train_mask,args); u1=m1.shared_state()
            base.seed_everything(train_seed); graph_runner.train_graph_regularized_base(m2,graph.data,graph.train_mask,candidate.incoming_core_state,args,round_index=round_index); u2=m2.shared_state()
            adapter_seed=train_seed+5_000_003
            base.seed_everything(adapter_seed); base.train_adapter(m1,graph.data,graph.train_mask,args)
            base.seed_everything(adapter_seed); base.train_adapter(m2,graph.data,graph.train_mask,args)
            s1=base.cpu_state(m1); s2=base.cpu_state(m2)
            overall=compare_states(s1,s2,round_index=round_index,client_id=cid,scope="full_client_state",rows=rows) and overall
            overall=compare_states(u1,u2,round_index=round_index,client_id=cid,scope="shared_upload",rows=rows) and overall
            original.state=s1; candidate.state=s2; original_uploads.append(u1); candidate_uploads.append(u2)
        global_state=base.weighted_average_states(original_uploads,counts)
        vectors=state_vectors(candidate_uploads,similarity_source="delta_initial",initial_state=initial_state,incoming_states=incoming)
        graph_matrix,_=infer_collaboration_graph(cosine_similarity_matrix(vectors),counts,alpha=0.0)
        aggregates=build_personalized_aggregates(candidate_uploads,graph_matrix,raw_sample_counts_for_alpha_zero=counts,alpha=0.0)
        for cid, aggregate in enumerate(aggregates):
            overall=compare_states(global_state,aggregate,round_index=round_index,client_id=cid,scope="next_incoming_core",rows=rows) and overall
            candidates[cid].incoming_core_state=clone_state(aggregate)
    output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    failures=[r for r in rows if r["status"]=="FAIL"]; max_abs=max(float(r["max_abs_diff"]) for r in rows)
    print("="*80); print("FedSLA-XN+Graph -> FedSLA-XN lockstep"); print(f"scenario={args.scenario} seed={args.seed} rounds={args.rounds} device=cpu")
    print(f"comparison_rows={len(rows)} failed_rows={len(failures)} max_abs_diff={max_abs:.9g}"); print(f"details={output}")
    if not overall or failures:
        print("[FEDSLA LOCKSTEP FAIL]"); [print(r) for r in failures[:30]]; raise SystemExit(1)
    print("[FEDSLA LOCKSTEP PASS] alpha=0, lambda=0 exactly equals rank-1 FedSLA-XN always")

if __name__ == "__main__": main()
