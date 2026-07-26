#!/usr/bin/env python3
from __future__ import annotations

import shutil
from pathlib import Path

RUNNER = Path("scripts/run_fedsla_xn.py")
if not RUNNER.is_file():
    raise RuntimeError("Run from the OpenFGL repository root")

text = RUNNER.read_text(encoding="utf-8")

import_line = (
    "from openfgl.flcore.fedsla_xn.fedscope_probe import "
    "collect_fedscope_probe\n"
)
if import_line not in text:
    anchor = (
        "from openfgl.flcore.fedsla_xn.data import "
        "ClientGraph, save_split_manifest\n"
    )
    if anchor not in text:
        raise RuntimeError("Runner import anchor not found")
    text = text.replace(anchor, anchor + import_line, 1)

csv_anchor = '''    client_csv = output / "client_metrics.csv"
    metrics_csv = output / "metrics.csv"
'''
csv_replacement = '''    client_csv = output / "client_metrics.csv"
    metrics_csv = output / "metrics.csv"
    fedscope_csv = output / "fedscope_probe.csv"
'''
if "fedscope_csv =" not in text:
    if csv_anchor not in text:
        raise RuntimeError("Runner CSV anchor not found")
    text = text.replace(csv_anchor, csv_replacement, 1)

probe_anchor = '''            adapter_snapshot = model.adapter_state()

            if args.method in {
                "oracle",
                "always",
                "rc",
            }:
'''
probe_replacement = '''            adapter_snapshot = model.adapter_state()

            if (
                args.fedscope_probe
                and args.method == "oracle"
                and round_index % args.fedscope_every == 0
            ):
                probe = collect_fedscope_probe(
                    model,
                    data,
                    calibration_mask,
                    band_count=args.fedscope_bands,
                    degree=args.fedscope_degree,
                    structural_probe_count=(
                        args.fedscope_structure_probes
                    ),
                    structural_seed=(
                        args.seed * 1_000_003
                        + graph.client_id * 10_007
                    ),
                )
                append_csv(
                    fedscope_csv,
                    {
                        "round": int(round_index),
                        "client_id": int(graph.client_id),
                        "dataset": str(graph.dataset_name),
                        "scenario": str(args.scenario),
                        "seed": int(args.seed),
                        "homophily": float(graph.homophily),
                        "label_high_frequency_ratio": float(
                            graph.label_high_frequency_ratio
                        ),
                        "band_centers": json.dumps(
                            probe["band_centers"],
                            separators=(",", ":"),
                        ),
                        "task_signature": json.dumps(
                            probe["task_signature"],
                            separators=(",", ":"),
                        ),
                        "structure_signature": json.dumps(
                            probe["structure_signature"],
                            separators=(",", ":"),
                        ),
                        "task_entropy": float(
                            probe["task_entropy"]
                        ),
                        "task_high_mass": float(
                            probe["task_high_mass"]
                        ),
                        "task_centroid": float(
                            probe["task_centroid"]
                        ),
                        "gradient_band_matrix": json.dumps(
                            probe["gradient_band_matrix"],
                            separators=(",", ":"),
                        ),
                        "gradient_norm": float(
                            probe["gradient_norm"]
                        ),
                    },
                )

            if args.method in {
                "oracle",
                "always",
                "rc",
            }:
'''
if "probe = collect_fedscope_probe(" not in text:
    if probe_anchor not in text:
        raise RuntimeError("Runner probe anchor not found")
    text = text.replace(probe_anchor, probe_replacement, 1)

parser_anchor = '''    parser.add_argument("--f1-tolerance", type=float, default=0.0)

    parser.add_argument("--train-ratio", type=float, default=0.30)
'''
parser_replacement = '''    parser.add_argument("--f1-tolerance", type=float, default=0.0)

    parser.add_argument("--fedscope-probe", type=int, default=0)
    parser.add_argument("--fedscope-every", type=int, default=2)
    parser.add_argument("--fedscope-bands", type=int, default=8)
    parser.add_argument("--fedscope-degree", type=int, default=12)
    parser.add_argument(
        "--fedscope-structure-probes",
        type=int,
        default=8,
    )

    parser.add_argument("--train-ratio", type=float, default=0.30)
'''
if "--fedscope-probe" not in text:
    if parser_anchor not in text:
        raise RuntimeError("Runner parser anchor not found")
    text = text.replace(parser_anchor, parser_replacement, 1)

bool_anchor = '''    arguments.force = bool(arguments.force)
    arguments.require_non_degrading_f1 = bool(
'''
bool_replacement = '''    arguments.force = bool(arguments.force)
    arguments.fedscope_probe = bool(arguments.fedscope_probe)
    arguments.require_non_degrading_f1 = bool(
'''
if "arguments.fedscope_probe = bool" not in text:
    if bool_anchor not in text:
        raise RuntimeError("Runner bool anchor not found")
    text = text.replace(bool_anchor, bool_replacement, 1)

backup = RUNNER.with_suffix(".py.before_fedscope_q1")
if not backup.exists():
    shutil.copy2(RUNNER, backup)

RUNNER.write_text(text, encoding="utf-8")
print(f"[BACKUP] {backup}")
print(f"[UPDATED] {RUNNER}")
