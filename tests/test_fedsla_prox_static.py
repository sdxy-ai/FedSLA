#!/usr/bin/env python3
from pathlib import Path
text=Path('scripts/run_fedsla_prox.py').read_text()
required=["if float(args.prox_mu) == 0.0:","ORIGINAL_TRAIN_BASE(model, data, train_mask, args)","model.set_train_scope('base')","model.shared_state()","0.5 * float(args.prox_mu) * prox_squared","base.train_adapter"]
# base.train_adapter is in frozen base runner rather than wrapper; wrapper must not replace it.
for token in required[:-1]: assert token in text, token
assert 'private_adapter' not in text.split('class ProximalBaseTrainer')[1].split('def build_parser')[0]
print('[FEDSLA-PROX STATIC PASS]')
