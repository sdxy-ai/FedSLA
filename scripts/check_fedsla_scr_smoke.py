#!/usr/bin/env python3
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
p=argparse.ArgumentParser(); p.add_argument('run_dir'); a=p.parse_args(); root=Path(a.run_dir)
required=['config.json','split_manifest.json','spectral_summaries.csv','spectral_routes.csv','gate_decisions.csv','client_metrics.csv','metrics.csv','run_complete.json']
missing=[x for x in required if not (root/x).is_file()]
if missing: raise RuntimeError(missing)
routes=pd.read_csv(root/'spectral_routes.csv'); clients=pd.read_csv(root/'client_metrics.csv'); metrics=pd.read_csv(root/'metrics.csv')
assert (routes.groupby('target_client_id').mixed_route_weight.sum()-1).abs().max()<1e-8
assert clients.effective_adapter_params.eq(138).all() and clients.shared_core_params.eq(8330).all()
assert np.isfinite(metrics.mean_val_macro_f1).all() and metrics.gate_accept_rate.between(0,1).all()
print('[FEDSLA-SCR SMOKE PASS]'); print(f"rounds={len(metrics)} clients={clients.client_id.nunique()} gate={metrics.gate_accept_rate.mean():.4f} self={metrics.mean_self_weight.mean():.4f} neff={metrics.mean_effective_neighbors.mean():.4f}")
