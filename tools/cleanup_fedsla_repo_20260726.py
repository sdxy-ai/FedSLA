#!/usr/bin/env python3
"""Safe repository cleanup planner for the frozen FedSLA-XN paper snapshot.

Default behavior is plan-only. Archive mode moves candidates while preserving
relative paths. It never permanently deletes files.
"""
from __future__ import annotations
import argparse
import csv
import fnmatch
import shutil
from pathlib import Path

KEEP_FILES = {
    'scripts/run_fedsla_xn.py',
    'scripts/fedsla_prox_utils.py',
    'scripts/run_fedsla_prox.py',
    'scripts/run_fedsla_prox_one.sh',
    'scripts/run_fedsla_prox_final200.sh',
    'scripts/analyze_fedsla_prox_final.py',
    'scripts/analyze_fedsla_prox_mechanism.py',
    'scripts/run_fedsla_prox_fast_screen.sh',
    'scripts/analyze_fedsla_prox_fast_screen.py',
    'scripts/check_fedsla_prox_smoke.py',
    'tests/test_fedsla_prox_math.py',
    'tests/test_fedsla_prox_static.py',
    'tests/test_fedsla_prox_lockstep.py',
    'FEDSLA_PROX_README.md',
    'logs/fedsla_prox_final200_v1.log',
}

KEEP_RESULT_PATTERNS = [
    'results/fedsla_prox_final200_v1_*',
    'results/fedsla_prox_final_analysis',
    'results/fedsla_prox_final_mechanism_analysis',
    'results/xn_rank1_final200_v1_mix6_*_200r_seed_*',
    'results/xn_rank1_horizon200_v1_mix10_*_200r_seed_*',
    'results/fedprox_final200_select_v1_mix6_mu10_200r_seed_*',
    'results/fedprox_final200_select_v1_mix10_mu0p1_200r_seed_*',
    'results/fedprox_core_final_analysis_v2',
    'results/ditto_final200_select_v1_*',
    'results/ditto_core_final_analysis*',
    'results/pfedgraph_core_final_analysis',
    'results/fedsla_scr_final_analysis',
    'results/fedsla_scr_final_safety_analysis',
    'results/fedsla_scr_v2_fast_screen_v1_analysis',
]

SCRIPT_ARCHIVE_TOKENS = [
    'pfedgraph','fedsla_xn_graph','fedsla_scr','scr_v2','hytg','fst','dsb',
    'bsr','bscr','supa','gatecheck','stage1','stage2','coarse','sweep',
    'boundary','patch','install_dsb'
]
TEST_ARCHIVE_TOKENS = [
    'pfedgraph','fedsla_xn_graph','fedsla_scr','hytg','fst','dsb','bsr','bscr',
    'fedprox_core','fedprox_mu0','ditto'
]
RESULT_ARCHIVE_TOKENS = [
    'smoke','lockstep','coarse','sweep','fast_screen','boundary','candidate',
    'probe','gatecheck','stage1','stage1b','stage2','debug','dev','quick',
    'horizon60','horizon80','horizon120'
]
RAW_FAILED_RESULT_PREFIXES = [
    'results/pfedgraph_', 'results/fedsla_xn_graph_',
    'results/fedsla_scr_', 'results/fedsla_scr_v2_'
]
LOG_ARCHIVE_TOKENS = ['smoke','coarse','sweep','fast_screen','lockstep','stage','debug']
BACKUP_SUFFIX_TOKENS = ['.before_', '.pyc']


def norm(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def matches_any(path: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(path, p) for p in patterns)


def protected(path: str) -> bool:
    if path in KEEP_FILES:
        return True
    if matches_any(path, KEEP_RESULT_PATTERNS):
        return True
    if path.startswith('data/') or path.startswith('openfgl/') or path.startswith('.git/'):
        return True
    return False


def classify(path: str, is_dir: bool) -> tuple[str,str]:
    if protected(path):
        return 'KEEP','final whitelist'
    low=path.lower()
    name=Path(path).name.lower()
    if '__pycache__' in low or name.endswith('.pyc'):
        return 'ARCHIVE','cache'
    if '.before_' in low:
        return 'ARCHIVE','backup copy'
    if path.startswith('scripts/') and any(t in low for t in SCRIPT_ARCHIVE_TOKENS):
        return 'ARCHIVE','legacy/failed script family'
    if path.startswith('tests/') and any(t in low for t in TEST_ARCHIVE_TOKENS):
        return 'ARCHIVE','legacy test family'
    if path.startswith('results/'):
        if any(path.startswith(p) for p in RAW_FAILED_RESULT_PREFIXES):
            return 'ARCHIVE','failed route raw run'
        if any(t in low for t in RESULT_ARCHIVE_TOKENS):
            return 'ARCHIVE','temporary experiment result'
    if path.startswith('logs/') and any(t in low for t in LOG_ARCHIVE_TOKENS):
        return 'ARCHIVE','temporary log'
    if name.endswith('.zip') and ('fedsla_' in name or 'patch' in name):
        return 'ARCHIVE','installation/patch archive'
    return 'REVIEW','not covered by explicit rule'


def inventory(root: Path):
    entries=[]
    # Top-level result directories are classified as units to avoid moving children twice.
    result_dirs=set()
    rroot=root/'results'
    if rroot.is_dir():
        result_dirs={p for p in rroot.iterdir() if p.is_dir()}
    skip_roots=result_dirs
    for base in ['scripts','tests','logs']:
        d=root/base
        if not d.exists(): continue
        for p in sorted(d.rglob('*')):
            if p.is_file() or p.name=='__pycache__':
                rel=norm(p,root)
                action,reason=classify(rel,p.is_dir())
                entries.append((action,rel,reason,'dir' if p.is_dir() else 'file'))
    for p in sorted(result_dirs):
        rel=norm(p,root)
        action,reason=classify(rel,True)
        entries.append((action,rel,reason,'dir'))
    for p in sorted(root.iterdir()):
        if p.name in {'.git','data','openfgl','scripts','tests','results','logs','_archive'}:
            continue
        if p.is_file():
            rel=norm(p,root)
            action,reason=classify(rel,False)
            if action!='REVIEW' or p.suffix in {'.zip','.pyc'} or '.before_' in p.name:
                entries.append((action,rel,reason,'file'))
    # Deduplicate
    seen=set(); out=[]
    for row in entries:
        if row[1] in seen: continue
        seen.add(row[1]); out.append(row)
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',default='.')
    ap.add_argument('--mode',choices=['inventory','plan','archive'],default='plan')
    ap.add_argument('--archive-root',default='_archive/legacy_fedsla_20260726')
    args=ap.parse_args()
    root=Path(args.root).resolve()
    if not (root/'scripts/run_fedsla_xn.py').is_file():
        raise SystemExit('[ERROR] Run from OpenFGL repository root; scripts/run_fedsla_xn.py missing.')
    rows=inventory(root)
    plan=root/'cleanup_plan.csv'
    with plan.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f); w.writerow(['action','path','reason','type']); w.writerows(rows)
    keep=root/'cleanup_keep_inventory.txt'
    keep.write_text('\n'.join(r[1] for r in rows if r[0]=='KEEP')+'\n',encoding='utf-8')
    counts={k:sum(1 for r in rows if r[0]==k) for k in ['KEEP','ARCHIVE','REVIEW']}
    print('[PLAN]',plan)
    print('[KEEP]',keep)
    print(counts)
    if args.mode!='archive':
        return
    archive=(root/args.archive_root).resolve()
    archive.mkdir(parents=True,exist_ok=True)
    moved=0
    # directories first at shallow depth, then files
    candidates=[r for r in rows if r[0]=='ARCHIVE']
    candidates.sort(key=lambda r:(0 if r[3]=='dir' else 1, r[1].count('/')))
    covered=[]
    for _,rel,reason,typ in candidates:
        src=root/rel
        if not src.exists(): continue
        if any(src.is_relative_to(c) for c in covered): continue
        dst=archive/rel
        dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists():
            raise SystemExit(f'[ERROR] Archive target exists: {dst}')
        shutil.move(str(src),str(dst))
        if typ=='dir': covered.append(src)
        moved+=1
        print(f'[MOVED] {rel}  # {reason}')
    print(f'[DONE] moved={moved} archive={archive}')
    print('No permanent deletion was performed.')

if __name__=='__main__':
    main()
