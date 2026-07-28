#!/usr/bin/env python3
from pathlib import Path
files=['scripts/run_fedsla_prox_rank.py','scripts/run_fedsla_prox_rank_one.sh','scripts/run_fedsla_rank_ablation200.sh','scripts/run_fedsla_twitch_mu_screen.sh','scripts/analyze_fedsla_rank_ablation.py','scripts/analyze_fedsla_client_tail.py','docs/FEDSLA_XN_THEORY_SUPPLEMENT.md']
for x in files:assert Path(x).is_file(),x
text=Path('scripts/run_fedsla_prox_rank.py').read_text()
assert '--adapter-gamma' not in text
assert "model.set_train_scope('base')" in text and 'differentiable_prox_squared' in text
print('[FEDSLA STRENGTHENING STATIC PASS]')
