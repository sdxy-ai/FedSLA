#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import shutil
import textwrap
from pathlib import Path
from typing import Optional


def leading_spaces(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def indent_block(block: str, spaces: int) -> str:
    clean = textwrap.dedent(block).strip("\n")
    return textwrap.indent(clean, " " * spaces) + "\n"


def insert_after_line(text: str, line_no: int, insertion: str) -> str:
    lines = text.splitlines(keepends=True)
    lines[line_no:line_no] = [insertion]
    return "".join(lines)


def insert_before_line(text: str, line_no: int, insertion: str) -> str:
    lines = text.splitlines(keepends=True)
    lines[line_no - 1:line_no - 1] = [insertion]
    return "".join(lines)


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"{label}: expected exactly one match, found {count}."
        )
    return text.replace(old, new, 1)


def call_name(node: ast.AST) -> Optional[str]:
    if not isinstance(node, ast.Call):
        return None
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def is_attr(node: ast.AST, owner: str, attr: str) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == attr
        and isinstance(node.value, ast.Name)
        and node.value.id == owner
    )


def subscript_string(node: ast.AST) -> Optional[str]:
    if not isinstance(node, ast.Subscript):
        return None
    slice_node = node.slice
    if isinstance(slice_node, ast.Constant) and isinstance(
        slice_node.value, str
    ):
        return slice_node.value
    return None


def find_class(tree: ast.Module, name: str) -> ast.ClassDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise RuntimeError(f"Class not found: {name}")


def find_method(
    class_node: ast.ClassDef,
    name: str,
) -> ast.FunctionDef:
    for node in class_node.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise RuntimeError(f"Method not found: {name}")


def find_self_assignment(
    method: ast.FunctionDef,
    attr: str,
) -> ast.Assign:
    matches = []
    for node in ast.walk(method):
        if not isinstance(node, ast.Assign):
            continue
        if any(is_attr(target, "self", attr) for target in node.targets):
            matches.append(node)
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one self.{attr} assignment, found {len(matches)}"
        )
    return matches[0]


def find_args_assignment(
    tree: ast.Module,
    attr: str,
) -> ast.Assign:
    matches = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if any(is_attr(target, "args", attr) for target in node.targets):
            matches.append(node)
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one args.{attr} assignment, found {len(matches)}"
        )
    return matches[0]


def find_parser_option(
    tree: ast.Module,
    option: str,
) -> ast.Expr:
    matches = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Expr):
            continue
        call = node.value
        if not isinstance(call, ast.Call):
            continue
        if call_name(call) != "add_argument" or not call.args:
            continue
        first = call.args[0]
        if (
            isinstance(first, ast.Constant)
            and first.value == option
        ):
            matches.append(node)
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one parser option {option}, found {len(matches)}"
        )
    return matches[0]


def find_build_call(
    method: ast.FunctionDef,
) -> ast.Call:
    matches = [
        node
        for node in ast.walk(method)
        if isinstance(node, ast.Call)
        and call_name(node) == "build_bscr_routing"
    ]
    if len(matches) != 1:
        raise RuntimeError(
            "Expected one build_bscr_routing call, "
            f"found {len(matches)}"
        )
    return matches[0]


def find_summary_assignment(
    method: ast.FunctionDef,
    key: str,
) -> ast.Assign:
    matches = []
    for node in ast.walk(method):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if not isinstance(target, ast.Subscript):
                continue
            if subscript_string(target) != key:
                continue
            value = target.value
            if is_attr(value, "self", "supa_summary"):
                matches.append(node)
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one supa_summary[{key!r}] assignment, "
            f"found {len(matches)}"
        )
    return matches[0]


def backup(path: Path) -> None:
    target = path.with_suffix(
        path.suffix + ".before_soft_agreement_v2"
    )
    if not target.exists():
        shutil.copy2(path, target)
        print(f"[BACKUP] {target}")


def patch_bscr_utils(text: str) -> str:
    # This file was introduced by the BSCR stage, so its controlled
    # blocks are intentionally patched exactly.
    if "agreement_mode: str =" not in text:
        text = replace_once(
            text,
            """    agreement_gate: bool,
    warmup_active: bool,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
""",
            """    agreement_gate: bool,
    warmup_active: bool,
    agreement_mode: str = "legacy",
    agreement_margin: float = 0.0,
    agreement_temperature: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
""",
            "build_bscr_routing signature",
        )

    if "resolved_agreement_mode =" not in text:
        text = replace_once(
            text,
            """    if not 0.0 <= stability_threshold <= 1.0:
        raise ValueError("stability_threshold must be in [0,1]")

    num_clients = ema_responses.size(0)
""",
            """    if not 0.0 <= stability_threshold <= 1.0:
        raise ValueError("stability_threshold must be in [0,1]")

    resolved_agreement_mode = str(
        agreement_mode
    ).strip().lower()
    if resolved_agreement_mode == "legacy":
        resolved_agreement_mode = (
            "hard" if agreement_gate else "off"
        )
    if resolved_agreement_mode not in {
        "hard",
        "soft",
        "off",
    }:
        raise ValueError(
            "agreement_mode must be one of "
            "['legacy', 'hard', 'soft', 'off']"
        )
    if float(agreement_temperature) <= 0.0:
        raise ValueError(
            "agreement_temperature must be positive"
        )

    num_clients = ema_responses.size(0)
""",
            "agreement validation",
        )

    if '"raw_agreement": zeros' not in text:
        text = replace_once(
            text,
            """            "agreement": zeros,
            "self_retention": torch.ones_like(zeros),
""",
            """            "agreement": zeros,
            "raw_agreement": zeros,
            "agreement_gate": zeros,
            "self_retention": torch.ones_like(zeros),
""",
            "single-client diagnostics",
        )

    if "raw_agreements = []" not in text:
        text = replace_once(
            text,
            """    stabilities = []
    agreements = []
    self_retentions = []
""",
            """    stabilities = []
    agreements = []
    raw_agreements = []
    agreement_gates = []
    self_retentions = []
""",
            "diagnostic lists",
        )

    if "agreement_gate_value = torch.sigmoid" not in text:
        old = """        peer_mix = peer_routes @ vectors
        agreement = F.cosine_similarity(vectors, peer_mix, dim=1, eps=1e-12)
        agreement = torch.clamp(agreement, min=0.0, max=1.0)

        self_retention = (
            float(alpha_min)
            + (float(alpha_max) - float(alpha_min)) * (1.0 - agreement)
        )
        self_retention = torch.clamp(
            self_retention,
            min=float(alpha_min),
            max=float(alpha_max),
        )

        route = (
            self_retention.unsqueeze(1) * identity
            + (1.0 - self_retention).unsqueeze(1) * peer_routes
        )
        route = route / (route.sum(dim=1, keepdim=True) + 1e-12)

        gate = agreement if agreement_gate else torch.ones_like(agreement)
        route_lambda = float(lambda_max) * confidence * stability * gate
        eligible = (
            (stability >= float(stability_threshold))
            & (agreement > 0.0)
            & (confidence > 0.0)
        )
"""
        new = """        peer_mix = peer_routes @ vectors
        raw_agreement = F.cosine_similarity(
            vectors,
            peer_mix,
            dim=1,
            eps=1e-12,
        )

        # Keep the original non-negative agreement for self-retention.
        # Soft Agreement changes only lambda gating, preserving a
        # clean one-factor comparison with the hard and off variants.
        agreement = torch.clamp(
            raw_agreement,
            min=0.0,
            max=1.0,
        )

        if resolved_agreement_mode == "hard":
            agreement_gate_value = agreement
        elif resolved_agreement_mode == "soft":
            agreement_gate_value = torch.sigmoid(
                (
                    raw_agreement
                    - float(agreement_margin)
                )
                / float(agreement_temperature)
            )
        else:
            agreement_gate_value = torch.ones_like(
                agreement
            )

        self_retention = (
            float(alpha_min)
            + (float(alpha_max) - float(alpha_min))
            * (1.0 - agreement)
        )
        self_retention = torch.clamp(
            self_retention,
            min=float(alpha_min),
            max=float(alpha_max),
        )

        route = (
            self_retention.unsqueeze(1) * identity
            + (1.0 - self_retention).unsqueeze(1)
            * peer_routes
        )
        route = route / (
            route.sum(dim=1, keepdim=True) + 1e-12
        )

        route_lambda = (
            float(lambda_max)
            * confidence
            * stability
            * agreement_gate_value
        )

        if resolved_agreement_mode == "soft":
            eligible_agreement = (
                raw_agreement
                > float(agreement_margin)
            )
        else:
            # Preserve the old hard/off floor eligibility exactly.
            eligible_agreement = agreement > 0.0

        eligible = (
            (stability >= float(stability_threshold))
            & eligible_agreement
            & (confidence > 0.0)
        )
"""
        text = replace_once(
            text,
            old,
            new,
            "agreement computation",
        )

    if "raw_agreements.append" not in text:
        text = replace_once(
            text,
            """        stabilities.append(stability)
        agreements.append(agreement)
        self_retentions.append(self_retention)
""",
            """        stabilities.append(stability)
        agreements.append(agreement)
        raw_agreements.append(raw_agreement)
        agreement_gates.append(
            agreement_gate_value
        )
        self_retentions.append(self_retention)
""",
            "diagnostic append",
        )

    if '"raw_agreement": torch.stack' not in text:
        text = replace_once(
            text,
            """        "stability": torch.stack(stabilities, dim=0),
        "agreement": torch.stack(agreements, dim=0),
        "self_retention": torch.stack(self_retentions, dim=0),
""",
            """        "stability": torch.stack(stabilities, dim=0),
        "agreement": torch.stack(agreements, dim=0),
        "raw_agreement": torch.stack(
            raw_agreements,
            dim=0,
        ),
        "agreement_gate": torch.stack(
            agreement_gates,
            dim=0,
        ),
        "self_retention": torch.stack(self_retentions, dim=0),
""",
            "diagnostics dictionary",
        )

    compile(text, "bscr_utils.py", "exec")
    return text


def patch_server(text: str) -> str:
    if "self.bscr_agreement_mode" not in text:
        tree = ast.parse(text)
        cls = find_class(tree, "FedSLAServer")
        init_method = find_method(cls, "__init__")
        node = find_self_assignment(
            init_method,
            "bscr_agreement_gate",
        )
        indent = leading_spaces(
            text.splitlines()[node.lineno - 1]
        )
        text = insert_after_line(
            text,
            node.end_lineno,
            indent_block(
                """
                self.bscr_agreement_mode = str(
                    getattr(
                        args,
                        "bscr_agreement_mode",
                        "legacy",
                    )
                ).strip().lower()
                self.bscr_agreement_margin = float(
                    getattr(
                        args,
                        "bscr_agreement_margin",
                        0.0,
                    )
                )
                self.bscr_agreement_temperature = float(
                    getattr(
                        args,
                        "bscr_agreement_temperature",
                        0.25,
                    )
                )
                """,
                indent,
            ),
        )

    if "Unsupported bscr_agreement_mode" not in text:
        tree = ast.parse(text)
        cls = find_class(tree, "FedSLAServer")
        init_method = find_method(cls, "__init__")
        target_if = None
        for node in ast.walk(init_method):
            if not isinstance(node, ast.If):
                continue
            test_text = ast.unparse(node.test)
            if "self.bscr_classifier_route" in test_text:
                target_if = node
                break
        if target_if is None:
            raise RuntimeError(
                "bscr_classifier_route validation not found"
            )
        indent = leading_spaces(
            text.splitlines()[target_if.lineno - 1]
        )
        text = insert_before_line(
            text,
            target_if.lineno,
            indent_block(
                """
                if self.bscr_agreement_mode not in [
                    "legacy",
                    "hard",
                    "soft",
                    "off",
                ]:
                    raise ValueError(
                        "Unsupported bscr_agreement_mode"
                    )
                if self.bscr_agreement_temperature <= 0.0:
                    raise ValueError(
                        "bscr_agreement_temperature "
                        "must be positive"
                    )
                """,
                indent,
            ),
        )

    if "agreement_mode=" not in text:
        tree = ast.parse(text)
        cls = find_class(tree, "FedSLAServer")
        method = find_method(cls, "_execute_bsr")
        call = find_build_call(method)

        keyword_names = {
            keyword.arg
            for keyword in call.keywords
            if keyword.arg is not None
        }
        if {
            "agreement_mode",
            "agreement_margin",
            "agreement_temperature",
        } & keyword_names:
            raise RuntimeError(
                "Soft Agreement keywords are partially present."
            )

        lines = text.splitlines(keepends=True)
        keyword_indent = None
        for line_no in range(call.lineno, call.end_lineno + 1):
            line = lines[line_no - 1]
            if "warmup_active=" in line:
                keyword_indent = leading_spaces(line)
                break
        if keyword_indent is None:
            for line_no in range(call.lineno, call.end_lineno + 1):
                line = lines[line_no - 1]
                if "agreement_gate=" in line:
                    keyword_indent = leading_spaces(line)
                    break
        if keyword_indent is None:
            keyword_indent = leading_spaces(
                lines[call.lineno - 1]
            ) + 4

        text = insert_before_line(
            text,
            call.end_lineno,
            indent_block(
                """
                agreement_mode=(
                    self.bscr_agreement_mode
                ),
                agreement_margin=(
                    self.bscr_agreement_margin
                ),
                agreement_temperature=(
                    self.bscr_agreement_temperature
                ),
                """,
                keyword_indent,
            ),
        )

    if "bscr_agreement_gate_mean" not in text:
        tree = ast.parse(text)
        cls = find_class(tree, "FedSLAServer")
        method = find_method(cls, "_execute_bsr")
        node = find_summary_assignment(
            method,
            "bscr_agreement_mean",
        )
        indent = leading_spaces(
            text.splitlines()[node.lineno - 1]
        )
        text = insert_after_line(
            text,
            node.end_lineno,
            indent_block(
                """
                self.supa_summary[
                    "bscr_raw_agreement_mean"
                ] = float(
                    bscr_diagnostics[
                        "raw_agreement"
                    ].mean().item()
                )
                self.supa_summary[
                    "bscr_agreement_gate_mean"
                ] = float(
                    bscr_diagnostics[
                        "agreement_gate"
                    ].mean().item()
                )
                """,
                indent,
            ),
        )

    compile(text, "server.py", "exec")
    return text


def patch_run_exp(text: str) -> str:
    if "--bscr_agreement_mode" not in text:
        tree = ast.parse(text)
        node = find_parser_option(
            tree,
            "--bscr_agreement_gate",
        )
        indent = leading_spaces(
            text.splitlines()[node.lineno - 1]
        )
        text = insert_after_line(
            text,
            node.end_lineno,
            indent_block(
                """
                parser.add_argument(
                    "--bscr_agreement_mode",
                    type=str,
                    default="legacy",
                    choices=[
                        "legacy",
                        "hard",
                        "soft",
                        "off",
                    ],
                )
                parser.add_argument(
                    "--bscr_agreement_margin",
                    type=float,
                    default=0.0,
                )
                parser.add_argument(
                    "--bscr_agreement_temperature",
                    type=float,
                    default=0.25,
                )
                """,
                indent,
            ),
        )

    if "args.bscr_agreement_mode" not in text:
        tree = ast.parse(text)
        node = find_args_assignment(
            tree,
            "bscr_agreement_gate",
        )
        indent = leading_spaces(
            text.splitlines()[node.lineno - 1]
        )
        text = insert_after_line(
            text,
            node.end_lineno,
            indent_block(
                """
                args.bscr_agreement_mode = (
                    cli.bscr_agreement_mode
                )
                args.bscr_agreement_margin = (
                    cli.bscr_agreement_margin
                )
                args.bscr_agreement_temperature = (
                    cli.bscr_agreement_temperature
                )
                """,
                indent,
            ),
        )

    if '"bscr_agreement_mode":' not in text:
        tree = ast.parse(text)
        matches = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Dict):
                continue
            for key_node, value_node in zip(
                node.keys,
                node.values,
            ):
                if (
                    isinstance(key_node, ast.Constant)
                    and key_node.value == "bscr_agreement_gate"
                ):
                    matches.append((key_node, value_node))
        if len(matches) != 1:
            raise RuntimeError(
                "Expected one config field "
                f"bscr_agreement_gate, found {len(matches)}"
            )
        key_node, value_node = matches[0]
        indent = leading_spaces(
            text.splitlines()[key_node.lineno - 1]
        )
        text = insert_after_line(
            text,
            value_node.end_lineno,
            indent_block(
                """
                "bscr_agreement_mode": (
                    args.bscr_agreement_mode
                ),
                "bscr_agreement_margin": (
                    args.bscr_agreement_margin
                ),
                "bscr_agreement_temperature": (
                    args.bscr_agreement_temperature
                ),
                """,
                indent,
            ),
        )

    compile(text, "run_exp.py", "exec")
    return text


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "AST-assisted, formatting-independent BSCR "
            "Soft Agreement patch."
        )
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
    )
    args = parser.parse_args()
    repo = args.repo.resolve()

    paths = {
        "bscr_utils": (
            repo
            / "openfgl/flcore/fedsla/bscr_utils.py"
        ),
        "server": (
            repo
            / "openfgl/flcore/fedsla/server.py"
        ),
        "run_exp": repo / "run_exp.py",
    }
    for path in paths.values():
        if not path.is_file():
            raise SystemExit(f"Missing required file: {path}")

    originals = {
        name: path.read_text(encoding="utf-8")
        for name, path in paths.items()
    }

    # Build all patched texts and compile them before touching disk.
    patched = {
        "bscr_utils": patch_bscr_utils(
            originals["bscr_utils"]
        ),
        "server": patch_server(
            originals["server"]
        ),
        "run_exp": patch_run_exp(
            originals["run_exp"]
        ),
    }

    for path in paths.values():
        backup(path)

    for name, path in paths.items():
        path.write_text(
            patched[name],
            encoding="utf-8",
        )
        print(f"[PATCHED] {path}")

    print(
        "[OK] Soft Agreement v2 applied; "
        "all patched files compile."
    )
    print(
        "Run: python -m py_compile "
        "openfgl/flcore/fedsla/bscr_utils.py "
        "openfgl/flcore/fedsla/server.py "
        "run_exp.py"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())