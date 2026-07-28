#!/usr/bin/env python3
from pathlib import Path

required = [
    Path("openfgl/flcore/fedssp_xn/model.py"),
    Path("openfgl/flcore/fedssp_xn/spectral_cache.py"),
    Path("scripts/run_fedssp_xn.py"),
    Path("scripts/analyze_fedssp_xn_final.py"),
]
for path in required:
    if not path.is_file():
        raise SystemExit(f"missing {path}")
text = Path("openfgl/flcore/fedssp_xn/model.py").read_text()
for token in [
    "shared_eig_encoder",
    "shared_filter_encoder",
    "local_preference",
    "private_mha",
    "eigenvectors[src] * eigenvectors[dst]",
]:
    if token not in text:
        raise SystemExit(f"missing token {token}")
print("[FEDSSP-XN STATIC PASS]")
