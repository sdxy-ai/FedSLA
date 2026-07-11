#!/usr/bin/env python3
"""
Validate the repository-root run_exp.py for FedSLA-SUPA-v3.

This script:
1. does not modify run_exp.py;
2. locates run_exp.py relative to this script, not the current working directory;
3. checks syntax and argparse definitions with AST;
4. loads run_exp.py by absolute file path;
5. sanitizes sys.argv before importing OpenFGL configuration;
6. verifies the seven SUPA-v3 arguments with an isolated parse_args() call.

Expected location:
    OpenFGL/scripts/patch_run_exp_supa_v3.py

Usage:
    cd /home/sdxy/project/OpenFGL-main/OpenFGL
    python scripts/patch_run_exp_supa_v3.py
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import py_compile
import sys
from typing import Dict, List, Set


SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parent.parent
RUN_EXP = REPO_ROOT / "run_exp.py"


REQUIRED_CLI_OPTIONS = {
    "--supa_fingerprint_source",
    "--supa_fp_momentum",
    "--supa_self_weight",
    "--supa_gate_mode",
    "--supa_gate_power",
    "--supa_blend_scope",
    "--supa_log_fingerprint",
}


REQUIRED_SHARED_SUPA_OPTIONS = {
    "--spectral_update_agg",
    "--supa_beta",
    "--supa_tau",
    "--supa_start_round",
    "--supa_layers",
    "--supa_normalize",
    "--supa_include_sample_weight",
    "--supa_center_fingerprint",
    "--supa_mask_self",
    "--supa_adaptive_beta",
    "--supa_min_beta",
    "--supa_conf_threshold",
}


REQUIRED_CONFIG_ATTRIBUTES = {
    "supa_fingerprint_source",
    "supa_fp_momentum",
    "supa_self_weight",
    "supa_gate_mode",
    "supa_gate_power",
    "supa_blend_scope",
    "supa_log_fingerprint",
}


TEST_ARGUMENTS = [
    str(RUN_EXP),
    "--exp",
    "validator_only",
    "--dataset",
    "BZR,PROTEINS,NCI1",
    "--simulation",
    "graph_fl_cross_domain",
    "--clients",
    "3",
    "--algorithm",
    "fedsla",
    "--model",
    "fedsla_cheb",
    "--supa_fingerprint_source",
    "client",
    "--supa_fp_momentum",
    "0.5",
    "--supa_self_weight",
    "0.5",
    "--supa_gate_mode",
    "entropy_hetero",
    "--supa_gate_power",
    "0.5",
    "--supa_blend_scope",
    "all",
    "--supa_log_fingerprint",
    "1",
]


def fail(message: str) -> None:
    raise SystemExit(f"FAIL: {message}")


def get_argument_options(tree: ast.AST) -> Set[str]:
    options: Set[str] = set()

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        function = node.func

        if not (
            isinstance(function, ast.Attribute)
            and function.attr == "add_argument"
        ):
            continue

        for argument in node.args:
            if (
                isinstance(argument, ast.Constant)
                and isinstance(argument.value, str)
                and argument.value.startswith("--")
            ):
                options.add(argument.value)

    return options


def get_args_assignments(tree: ast.AST) -> Set[str]:
    attributes: Set[str] = set()

    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue

        if isinstance(node, ast.Assign):
            targets: List[ast.expr] = list(node.targets)
        else:
            targets = [node.target]

        for target in targets:
            if not isinstance(target, ast.Attribute):
                continue

            if (
                isinstance(target.value, ast.Name)
                and target.value.id == "args"
            ):
                attributes.add(target.attr)

    return attributes


def load_run_exp_module():
    """
    Load run_exp.py directly from its absolute path.

    This avoids `ModuleNotFoundError` when the validator is executed from
    scripts/, where sys.path[0] points to the scripts directory.
    """
    module_name = "_fedsla_supa_v3_run_exp_validator"

    spec = importlib.util.spec_from_file_location(
        module_name,
        RUN_EXP,
    )

    if spec is None or spec.loader is None:
        fail(
            f"Could not create an import specification for {RUN_EXP}"
        )

    module = importlib.util.module_from_spec(spec)

    # Make OpenFGL imports resolvable even when this script is launched from
    # outside the repository root.
    repo_root_str = str(REPO_ROOT)

    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)

    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    return module


def validate_isolated_parse_args() -> Dict[str, object]:
    original_argv = list(sys.argv)

    try:
        # Prevent openfgl.config from seeing the validator's own arguments.
        sys.argv = [str(RUN_EXP)]

        module = load_run_exp_module()

        if not hasattr(module, "parse_args"):
            fail("run_exp.py does not define parse_args().")

        sys.argv = list(TEST_ARGUMENTS)
        parsed = module.parse_args()

        return {
            name: getattr(parsed, name)
            for name in REQUIRED_CONFIG_ATTRIBUTES
        }
    finally:
        sys.argv = original_argv


def main() -> None:
    if not RUN_EXP.exists():
        fail(
            "run_exp.py was not found at the expected location:\n"
            f"  {RUN_EXP}"
        )

    try:
        py_compile.compile(
            str(RUN_EXP),
            doraise=True,
        )
    except py_compile.PyCompileError as error:
        fail(
            "run_exp.py contains a syntax error:\n"
            f"{error}"
        )

    source = RUN_EXP.read_text(encoding="utf-8")

    try:
        tree = ast.parse(
            source,
            filename=str(RUN_EXP),
        )
    except SyntaxError as error:
        fail(
            "AST parsing failed:\n"
            f"{error}"
        )

    available_options = get_argument_options(tree)

    missing_options = sorted(
        (
            REQUIRED_SHARED_SUPA_OPTIONS
            | REQUIRED_CLI_OPTIONS
        )
        - available_options
    )

    if missing_options:
        fail(
            "run_exp.py is missing argparse options:\n  - "
            + "\n  - ".join(missing_options)
        )

    assigned_attributes = get_args_assignments(tree)

    missing_mappings = sorted(
        REQUIRED_CONFIG_ATTRIBUTES
        - assigned_attributes
    )

    if missing_mappings:
        fail(
            "run_exp.py is missing cli-to-config mappings:\n  - args."
            + "\n  - args.".join(missing_mappings)
        )

    try:
        parsed_values = validate_isolated_parse_args()
    except SystemExit as error:
        fail(
            "run_exp.parse_args() rejected the SUPA-v3 test "
            f"arguments. SystemExit code: {error.code}"
        )
    except Exception as error:
        fail(
            "The isolated parse_args() validation failed:\n"
            f"{type(error).__name__}: {error}"
        )

    expected_values = {
        "supa_fingerprint_source": "client",
        "supa_fp_momentum": 0.5,
        "supa_self_weight": 0.5,
        "supa_gate_mode": "entropy_hetero",
        "supa_gate_power": 0.5,
        "supa_blend_scope": "all",
        "supa_log_fingerprint": 1,
    }

    mismatches = []

    for name, expected in expected_values.items():
        actual = parsed_values[name]

        if actual != expected:
            mismatches.append(
                f"{name}: expected {expected!r}, got {actual!r}"
            )

    if mismatches:
        fail(
            "parse_args() returned unexpected values:\n  - "
            + "\n  - ".join(mismatches)
        )

    print("PASS: run_exp.py is ready for FedSLA-SUPA-v3.")
    print(f"Repository root: {REPO_ROOT}")
    print(f"Validated file : {RUN_EXP}")
    print("")
    print("Verified argparse options:")

    for option in sorted(REQUIRED_CLI_OPTIONS):
        print(f"  - {option}")

    print("")
    print("Verified cli-to-config mappings:")

    for attribute in sorted(REQUIRED_CONFIG_ATTRIBUTES):
        print(f"  - args.{attribute}")

    print("")
    print("Verified isolated parse_args() values:")

    for name in sorted(parsed_values):
        print(f"  - {name} = {parsed_values[name]!r}")

    print("")
    print("No file was modified.")


if __name__ == "__main__":
    main()