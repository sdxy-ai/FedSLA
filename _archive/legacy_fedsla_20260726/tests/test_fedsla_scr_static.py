#!/usr/bin/env python3
import sys
from pathlib import Path as _Path
_ROOT=_Path(__file__).resolve().parents[1]
sys.path.insert(0,str(_ROOT))
from pathlib import Path
text=(Path(__file__).resolve().parents[1]/'scripts/run_fedsla_scr.py').read_text()
for x in ['spectral_summary(','build_spectral_route(','paired_bootstrap_lcb(','safe_accept','safe_reject','incoming_global=clone_state(global_state)','incoming_candidate=clone_state(candidates[i])']: assert x in text,x
assert 'adapter_state()' not in text
print('[STATIC PASS]')
