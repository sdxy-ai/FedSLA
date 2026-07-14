#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import re
import shutil
import textwrap
from pathlib import Path
from typing import Iterable, Optional


BSCR_IMPORT = """from openfgl.flcore.fedsla.bscr_utils import (
    build_bscr_routing,
    remove_weighted_consensus,
    save_bscr_diagnostics,
    uniformize_peer_routes,
    update_ema_by_client,
)
"""

BSCR_ATTRS = """
# BSCR: consensus-residual sparse band routing.
self.bscr_ema_mu = float(getattr(args, "bscr_ema_mu", 0.9))
self.bscr_peer_k = int(getattr(args, "bscr_peer_k", -1))
self.bscr_mutual_topk = bool(
    getattr(args, "bscr_mutual_topk", True)
)
self.bscr_lambda_max = float(
    getattr(args, "bscr_lambda_max", 0.5)
)
self.bscr_lambda_floor = float(
    getattr(args, "bscr_lambda_floor", 0.05)
)
self.bscr_stability_threshold = float(
    getattr(args, "bscr_stability_threshold", 0.5)
)
self.bscr_alpha_min = float(
    getattr(args, "bscr_alpha_min", 0.5)
)
self.bscr_alpha_max = float(
    getattr(args, "bscr_alpha_max", 0.9)
)
self.bscr_agreement_gate = bool(
    getattr(args, "bscr_agreement_gate", True)
)
self.bscr_warmup_rounds = int(
    getattr(args, "bscr_warmup_rounds", 5)
)
self.bscr_classifier_route = str(
    getattr(args, "bscr_classifier_route", "global")
).strip().lower()

# Persistent states are keyed by real client IDs.
self.bscr_ema_by_client = {}
self.bscr_neighbor_history = {}
"""

BSCR_VALIDATION = """
if not 0.0 <= self.bscr_ema_mu < 1.0:
    raise ValueError("bscr_ema_mu must be in [0,1)")
if not (
    0.0
    <= self.bscr_lambda_floor
    <= self.bscr_lambda_max
    <= 1.0
):
    raise ValueError(
        "require 0 <= bscr_lambda_floor "
        "<= bscr_lambda_max <= 1"
    )
if not (
    0.0
    <= self.bscr_alpha_min
    <= self.bscr_alpha_max
    <= 1.0
):
    raise ValueError(
        "require 0 <= bscr_alpha_min "
        "<= bscr_alpha_max <= 1"
    )
if not 0.0 <= self.bscr_stability_threshold <= 1.0:
    raise ValueError(
        "bscr_stability_threshold must be in [0,1]"
    )
if self.bscr_warmup_rounds < 0:
    raise ValueError("bscr_warmup_rounds must be >= 0")
if self.bscr_classifier_route not in [
    "global",
    "mean",
    "energy_weighted",
]:
    raise ValueError("Unsupported bscr_classifier_route")
"""

ROUTING_BLOCK = """
bscr_diagnostics = {}

if self.supa_route_mode in {
    "bsr",
    "bsr_uniform_peer",
}:
    (
        routes,
        normalized_energy,
        direction_similarity,
    ) = compute_band_routes(
        delta_responses,
        band_masks,
        base_weights,
        tau=self.supa_tau,
        similarity_mode=self.bsr_similarity,
        direction_weight=self.bsr_direction_weight,
        energy_tau=self.bsr_energy_tau,
        include_sample_weight=(
            self.supa_include_sample_weight
        ),
        mask_self=self.supa_mask_self,
    )

    # Keep the old BSR beta so this is a clean attribution study.
    mean_route = routes.mean(dim=0)
    fallback_beta = self._compute_adaptive_beta(mean_route)
    (
        band_betas,
        band_entropy,
    ) = compute_band_betas(
        routes,
        beta_max=self.supa_beta,
        beta_min=self.supa_min_beta,
        band_gate=self.bsr_band_gate,
        conf_threshold=self.supa_conf_threshold,
        fallback_client_beta=fallback_beta,
    )

    if self.supa_route_mode == "bsr_uniform_peer":
        # Preserve each row's self weight; make only peers uniform.
        routes = uniformize_peer_routes(routes)

    (
        classifier_routes,
        classifier_betas,
    ) = combine_classifier_routes(
        routes,
        band_betas,
        normalized_energy,
        self.bsr_classifier_route,
    )

else:
    # Step 1: remove the cross-client common update direction.
    residual_responses, _ = remove_weighted_consensus(
        delta_responses,
        base_weights,
    )

    # Step 2: maintain client-keyed time-stable fingerprints.
    ema_responses = update_ema_by_client(
        residual_responses,
        active_client_ids,
        self.bscr_ema_by_client,
        self.bscr_ema_mu,
    )

    # Step 3: construct peer-only mutual-Top-k sparse routes.
    warmup_active = (
        self.round
        < self.supa_start_round
        + self.bscr_warmup_rounds
    )
    (
        routes,
        band_betas,
        bscr_diagnostics,
    ) = build_bscr_routing(
        ema_responses,
        band_masks,
        active_client_ids,
        self.bscr_neighbor_history,
        tau=self.supa_tau,
        peer_k=self.bscr_peer_k,
        mutual_topk=self.bscr_mutual_topk,
        lambda_max=self.bscr_lambda_max,
        lambda_floor=self.bscr_lambda_floor,
        stability_threshold=self.bscr_stability_threshold,
        alpha_min=self.bscr_alpha_min,
        alpha_max=self.bscr_alpha_max,
        agreement_gate=self.bscr_agreement_gate,
        warmup_active=warmup_active,
    )

    normalized_energy = bscr_diagnostics[
        "normalized_energy"
    ]
    direction_similarity = bscr_diagnostics[
        "direction_similarity"
    ]
    # For BSCR this is peer-only entropy.
    band_entropy = bscr_diagnostics["peer_entropy"]

    (
        classifier_routes,
        classifier_betas,
    ) = combine_classifier_routes(
        routes,
        band_betas,
        normalized_energy,
        self.bscr_classifier_route,
    )

    # Save the actual route strength used in reconstruction.
    bscr_diagnostics["band_lambdas"] = (
        band_betas.detach().clone()
    )
    save_bscr_diagnostics(
        result_root=getattr(
            self.args,
            "result_root",
            "./results",
        ),
        exp_name=getattr(
            self.args,
            "exp_name",
            getattr(self.args, "exp", "bscr"),
        ),
        round_id=self.round,
        client_ids=active_client_ids,
        diagnostics=bscr_diagnostics,
    )
"""

SUMMARY_UPDATE = """
if self.supa_route_mode == "bsr_uniform_peer":
    self.supa_summary[
        "route_mode_bsr_uniform_peer"
    ] = 1.0
elif self.supa_route_mode == "bscr":
    self.supa_summary["route_mode_bscr"] = 1.0
    self.supa_summary["bscr_lambda_mean"] = float(
        band_betas.mean().item()
    )
    self.supa_summary[
        "bscr_peer_confidence_mean"
    ] = float(
        bscr_diagnostics["peer_confidence"].mean().item()
    )
    self.supa_summary["bscr_stability_mean"] = float(
        bscr_diagnostics["stability"].mean().item()
    )
    self.supa_summary["bscr_agreement_mean"] = float(
        bscr_diagnostics["agreement"].mean().item()
    )
    self.supa_summary[
        "bscr_self_retention_mean"
    ] = float(
        bscr_diagnostics["self_retention"].mean().item()
    )
    self.supa_summary[
        "bscr_effective_neighbors_mean"
    ] = float(
        bscr_diagnostics[
            "effective_neighbors"
        ].mean().item()
    )
    self.supa_summary["bscr_peer_gap_mean"] = float(
        bscr_diagnostics["peer_gap"].mean().item()
    )
"""

RUNEXP_BSCR_ARGS = """
parser.add_argument(
    "--bscr_ema_mu",
    type=float,
    default=0.9,
)
parser.add_argument(
    "--bscr_peer_k",
    type=int,
    default=-1,
    help="-1 means ceil(sqrt(num_clients)).",
)
parser.add_argument(
    "--bscr_mutual_topk",
    type=int,
    default=1,
)
parser.add_argument(
    "--bscr_lambda_max",
    type=float,
    default=0.5,
)
parser.add_argument(
    "--bscr_lambda_floor",
    type=float,
    default=0.05,
)
parser.add_argument(
    "--bscr_stability_threshold",
    type=float,
    default=0.5,
)
parser.add_argument(
    "--bscr_alpha_min",
    type=float,
    default=0.5,
)
parser.add_argument(
    "--bscr_alpha_max",
    type=float,
    default=0.9,
)
parser.add_argument(
    "--bscr_agreement_gate",
    type=int,
    default=1,
)
parser.add_argument(
    "--bscr_warmup_rounds",
    type=int,
    default=5,
)
parser.add_argument(
    "--bscr_classifier_route",
    type=str,
    default="global",
    choices=["global", "mean", "energy_weighted"],
)
"""

RUNEXP_MAPPING = """
args.bscr_ema_mu = cli.bscr_ema_mu
args.bscr_peer_k = cli.bscr_peer_k
args.bscr_mutual_topk = bool(cli.bscr_mutual_topk)
args.bscr_lambda_max = cli.bscr_lambda_max
args.bscr_lambda_floor = cli.bscr_lambda_floor
args.bscr_stability_threshold = (
    cli.bscr_stability_threshold
)
args.bscr_alpha_min = cli.bscr_alpha_min
args.bscr_alpha_max = cli.bscr_alpha_max
args.bscr_agreement_gate = bool(
    cli.bscr_agreement_gate
)
args.bscr_warmup_rounds = cli.bscr_warmup_rounds
args.bscr_classifier_route = cli.bscr_classifier_route
"""

RUNEXP_FIELDS = """
"bscr_ema_mu": args.bscr_ema_mu,
"bscr_peer_k": args.bscr_peer_k,
"bscr_mutual_topk": args.bscr_mutual_topk,
"bscr_lambda_max": args.bscr_lambda_max,
"bscr_lambda_floor": args.bscr_lambda_floor,
"bscr_stability_threshold": (
    args.bscr_stability_threshold
),
"bscr_alpha_min": args.bscr_alpha_min,
"bscr_alpha_max": args.bscr_alpha_max,
"bscr_agreement_gate": args.bscr_agreement_gate,
"bscr_warmup_rounds": args.bscr_warmup_rounds,
"bscr_classifier_route": args.bscr_classifier_route,
"""


def leading_spaces(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def indent_block(block: str, spaces: int) -> str:
    block = textwrap.dedent(block).strip("\n")
    return textwrap.indent(block, " " * spaces) + "\n"


def replace_line_range(
    text: str,
    start_line: int,
    end_line: int,
    replacement: str,
) -> str:
    lines = text.splitlines(keepends=True)
    lines[start_line - 1 : end_line] = [replacement]
    return "".join(lines)


def insert_after_line(text: str, line_no: int, insertion: str) -> str:
    lines = text.splitlines(keepends=True)
    lines[line_no:line_no] = [insertion]
    return "".join(lines)


def call_name(node: ast.AST) -> Optional[str]:
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def is_self_attr(node: ast.AST, name: str) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == name
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    )


def is_args_attr(node: ast.AST, name: str) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == name
        and isinstance(node.value, ast.Name)
        and node.value.id == "args"
    )


def find_class(tree: ast.Module, name: str) -> ast.ClassDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise RuntimeError(f"Class {name} not found")


def find_method(class_node: ast.ClassDef, name: str) -> ast.FunctionDef:
    for node in class_node.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise RuntimeError(f"Method {name} not found")


def find_assignment_to_self(
    method: ast.FunctionDef,
    attr_name: str,
) -> list[ast.Assign]:
    result = []
    for node in ast.walk(method):
        if isinstance(node, ast.Assign):
            if any(is_self_attr(target, attr_name) for target in node.targets):
                result.append(node)
    return sorted(result, key=lambda item: item.lineno)


def find_assignment_call(
    method: ast.FunctionDef,
    function_name: str,
) -> ast.Assign:
    for node in ast.walk(method):
        if (
            isinstance(node, ast.Assign)
            and call_name(node.value) == function_name
        ):
            return node
    raise RuntimeError(
        f"Assignment calling {function_name} not found"
    )


def find_parser_call(
    tree: ast.Module,
    option_name: str,
) -> ast.Expr:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Expr):
            continue
        call = node.value
        if not isinstance(call, ast.Call):
            continue
        if call_name(call) != "add_argument":
            continue
        if not call.args:
            continue
        first = call.args[0]
        if (
            isinstance(first, ast.Constant)
            and first.value == option_name
        ):
            return node
    raise RuntimeError(f"Parser option {option_name} not found")


def find_args_assignment(
    tree: ast.Module,
    attr_name: str,
) -> ast.Assign:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if any(is_args_attr(target, attr_name) for target in node.targets):
            return node
    raise RuntimeError(f"args.{attr_name} assignment not found")


def backup(path: Path, suffix: str) -> Path:
    destination = path.with_suffix(path.suffix + suffix)
    if not destination.exists():
        shutil.copy2(path, destination)
        print(f"[BACKUP] {destination}")
    return destination


def patch_server(text: str) -> str:
    # 1) Import.
    if "from openfgl.flcore.fedsla.bscr_utils import" not in text:
        marker = "class FedSLAServer"
        position = text.find(marker)
        if position < 0:
            raise RuntimeError("FedSLAServer class marker not found")
        text = text[:position] + BSCR_IMPORT + "\n" + text[position:]

    # 2) Attributes after self.bsr_classifier_route.
    if "self.bscr_ema_mu" not in text:
        tree = ast.parse(text)
        cls = find_class(tree, "FedSLAServer")
        init_method = find_method(cls, "__init__")
        assignments = find_assignment_to_self(
            init_method,
            "bsr_classifier_route",
        )
        if not assignments:
            raise RuntimeError(
                "self.bsr_classifier_route assignment not found"
            )
        node = assignments[-1]
        line = text.splitlines()[node.lineno - 1]
        indent = leading_spaces(line)
        text = insert_after_line(
            text,
            node.end_lineno,
            indent_block(BSCR_ATTRS, indent),
        )

    # 3) Extend route-mode validation.
    text, count = re.subn(
        r'if\s+self\.supa_route_mode\s+not\s+in\s+\[\s*'
        r'"single"\s*,\s*"bsr"\s*\]\s*:',
        'if self.supa_route_mode not in [\n'
        '            "single",\n'
        '            "bsr",\n'
        '            "bsr_uniform_peer",\n'
        '            "bscr",\n'
        '        ]:',
        text,
        count=1,
    )
    if count == 0 and '"bsr_uniform_peer"' not in text:
        raise RuntimeError("Route-mode validation was not recognized")
    text = text.replace(
        "['single', 'bsr']",
        "['single', 'bsr', 'bsr_uniform_peer', 'bscr']",
    )

    # 4) Parameter validation.
    if 'bscr_ema_mu must be in [0,1)' not in text:
        marker = "        if self.supa_anchor_mode not in ["
        position = text.find(marker)
        if position < 0:
            raise RuntimeError(
                "supa_anchor_mode validation marker not found"
            )
        text = (
            text[:position]
            + indent_block(BSCR_VALIDATION, 8)
            + text[position:]
        )

    # 5) Dispatch execute() via AST, independent of formatting.
    tree = ast.parse(text)
    cls = find_class(tree, "FedSLAServer")
    execute_method = find_method(cls, "execute")
    execute_replacement = indent_block(
        """
        def execute(self):
            if self.supa_route_mode in {
                "bsr",
                "bsr_uniform_peer",
                "bscr",
            }:
                return self._execute_bsr()
            return self._execute_single()
        """,
        4,
    )
    text = replace_line_range(
        text,
        execute_method.lineno,
        execute_method.end_lineno,
        execute_replacement,
    )

    # 6) Replace only the three old route-computation assignments.
    # Make this step idempotent so the patcher can be rerun safely.
    if "residual_responses, _ = remove_weighted_consensus" not in text:
        tree = ast.parse(text)
        cls = find_class(tree, "FedSLAServer")
        method = find_method(cls, "_execute_bsr")
        start_node = find_assignment_call(
            method,
            "compute_band_routes",
        )
        end_node = find_assignment_call(
            method,
            "combine_classifier_routes",
        )
        start_line_text = text.splitlines()[start_node.lineno - 1]
        route_indent = leading_spaces(start_line_text)
        text = replace_line_range(
            text,
            start_node.lineno,
            end_node.end_lineno,
            indent_block(ROUTING_BLOCK, route_indent),
        )

    # 7) Add useful summary fields after the final supa_summary assignment.
    if '"route_mode_bscr"' not in text:
        tree = ast.parse(text)
        cls = find_class(tree, "FedSLAServer")
        method = find_method(cls, "_execute_bsr")
        summary_assignments = find_assignment_to_self(
            method,
            "supa_summary",
        )
        if not summary_assignments:
            raise RuntimeError(
                "Final self.supa_summary assignment not found"
            )
        final_summary = summary_assignments[-1]
        line = text.splitlines()[final_summary.lineno - 1]
        summary_indent = leading_spaces(line)
        text = insert_after_line(
            text,
            final_summary.end_lineno,
            indent_block(SUMMARY_UPDATE, summary_indent),
        )

    compile(text, "server.py", "exec")
    return text


def patch_run_exp(text: str) -> str:
    # 1) args.exp alias for the existing BSR snapshot saver.
    if "args.exp = cli.exp" not in text:
        tree = ast.parse(text)
        exp_name_node = find_args_assignment(
            tree,
            "exp_name",
        )
        line = text.splitlines()[exp_name_node.lineno - 1]
        indent = leading_spaces(line)
        text = insert_after_line(
            text,
            exp_name_node.end_lineno,
            indent_block("args.exp = cli.exp", indent),
        )

    # 2) Replace the complete --supa_route_mode parser call via AST.
    tree = ast.parse(text)
    route_option = find_parser_call(
        tree,
        "--supa_route_mode",
    )
    line = text.splitlines()[route_option.lineno - 1]
    indent = leading_spaces(line)
    option_replacement = indent_block(
        """
        parser.add_argument(
            "--supa_route_mode",
            type=str,
            default="single",
            choices=[
                "single",
                "bsr",
                "bsr_uniform_peer",
                "bscr",
            ],
        )
        """,
        indent,
    )
    text = replace_line_range(
        text,
        route_option.lineno,
        route_option.end_lineno,
        option_replacement,
    )

    # 3) Add BSCR parser arguments after --bsr_classifier_route.
    if "--bscr_ema_mu" not in text:
        tree = ast.parse(text)
        classifier_option = find_parser_call(
            tree,
            "--bsr_classifier_route",
        )
        line = text.splitlines()[
            classifier_option.lineno - 1
        ]
        indent = leading_spaces(line)
        text = insert_after_line(
            text,
            classifier_option.end_lineno,
            indent_block(RUNEXP_BSCR_ARGS, indent),
        )

    # 4) Map cli.* to config.args after args.bsr_classifier_route.
    if "args.bscr_ema_mu = cli.bscr_ema_mu" not in text:
        tree = ast.parse(text)
        mapping_node = find_args_assignment(
            tree,
            "bsr_classifier_route",
        )
        line = text.splitlines()[mapping_node.lineno - 1]
        indent = leading_spaces(line)
        text = insert_after_line(
            text,
            mapping_node.end_lineno,
            indent_block(RUNEXP_MAPPING, indent),
        )

    # 5) Print parameters in the experiment configuration.
    if '"bscr_ema_mu": args.bscr_ema_mu' not in text:
        marker = '        "gcfl_eps1": args.gcfl_eps1,\n'
        position = text.find(marker)
        if position < 0:
            raise RuntimeError(
                'fields marker "gcfl_eps1" not found'
            )
        text = (
            text[:position]
            + indent_block(RUNEXP_FIELDS, 8)
            + text[position:]
        )

    compile(text, "run_exp.py", "exec")
    return text


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Robust AST-based BSCR patch for "
            "branch 20260713-fedsla-gcfl."
        )
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
    )
    args = parser.parse_args()
    repo = args.repo.resolve()

    server_path = repo / "openfgl/flcore/fedsla/server.py"
    run_exp_path = repo / "run_exp.py"
    bscr_utils_path = (
        repo / "openfgl/flcore/fedsla/bscr_utils.py"
    )

    for path in (
        server_path,
        run_exp_path,
        bscr_utils_path,
    ):
        if not path.is_file():
            raise SystemExit(f"Missing required file: {path}")

    original_server = server_path.read_text(encoding="utf-8")
    original_run_exp = run_exp_path.read_text(encoding="utf-8")

    backup(server_path, ".before_bscr_v2")
    backup(run_exp_path, ".before_bscr_v2")

    # Build and syntax-check both outputs before modifying either file.
    patched_server = patch_server(original_server)
    patched_run_exp = patch_run_exp(original_run_exp)

    server_path.write_text(patched_server, encoding="utf-8")
    run_exp_path.write_text(patched_run_exp, encoding="utf-8")

    print(f"[PATCHED] {server_path}")
    print(f"[PATCHED] {run_exp_path}")
    print("[OK] Both patched files passed Python compilation.")
    print()
    print("Next:")
    print(
        "python -m py_compile "
        "openfgl/flcore/fedsla/bscr_utils.py "
        "openfgl/flcore/fedsla/server.py "
        "run_exp.py"
    )
    print(
        'python run_exp.py --help | '
        'grep -E "bscr|bsr_uniform"'
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())