#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import shutil
from pathlib import Path


WRAPPER = r'''

def build_bscr_routing(
    *args,
    strength_mode: str = "coupled",
    peer_lambda_max: float = 0.25,
    **kwargs,
):
    # Backward-compatible wrapper with optional self/peer decoupling.
    resolved_strength_mode = str(
        strength_mode
    ).strip().lower()
    if resolved_strength_mode not in {
        "coupled",
        "decoupled_peer",
    }:
        raise ValueError(
            "strength_mode must be one of "
            "['coupled', 'decoupled_peer']"
        )
    if float(peer_lambda_max) < 0.0:
        raise ValueError(
            "peer_lambda_max must be non-negative"
        )

    routes, band_lambdas, diagnostics = (
        _build_bscr_routing_coupled(
            *args,
            **kwargs,
        )
    )
    diagnostics = dict(diagnostics)

    if "self_retention" not in diagnostics:
        raise KeyError(
            "BSCR diagnostics do not contain self_retention"
        )

    self_retention = diagnostics[
        "self_retention"
    ]
    lambda_self = (
        band_lambdas * self_retention
    )
    coupled_peer = (
        band_lambdas
        * (1.0 - self_retention)
    )

    diagnostics["lambda_self"] = lambda_self
    diagnostics["lambda_peer"] = coupled_peer
    diagnostics["band_lambdas"] = band_lambdas

    if resolved_strength_mode == "coupled":
        return routes, band_lambdas, diagnostics

    required = [
        "agreement",
        "peer_confidence",
        "stability",
    ]
    missing = [
        key
        for key in required
        if key not in diagnostics
    ]
    if missing:
        raise KeyError(
            "Missing BSCR diagnostics required for "
            f"decoupled_peer: {missing}"
        )

    agreement = diagnostics["agreement"]
    confidence = diagnostics["peer_confidence"]
    stability = diagnostics["stability"]

    # Reuse the original Hard-BSCR nonzero mask so the new peer
    # term cannot bypass stability, confidence, or agreement checks.
    eligible = band_lambdas > 0.0
    if bool(kwargs.get("warmup_active", False)):
        eligible = torch.zeros_like(
            eligible,
            dtype=torch.bool,
        )

    lambda_peer = (
        float(peer_lambda_max)
        * confidence
        * stability
        * agreement
    )
    lambda_peer = torch.where(
        eligible,
        lambda_peer,
        torch.zeros_like(lambda_peer),
    )

    total_lambda = lambda_self + lambda_peer
    decoupled_retention = torch.where(
        total_lambda > 1e-12,
        lambda_self / (total_lambda + 1e-12),
        torch.ones_like(total_lambda),
    )
    decoupled_retention = torch.clamp(
        decoupled_retention,
        min=0.0,
        max=1.0,
    )

    peer_routes = diagnostics.get("peer_routes")
    if peer_routes is None:
        num_clients = routes.size(-1)
        identity = torch.eye(
            num_clients,
            device=routes.device,
            dtype=routes.dtype,
        ).unsqueeze(0).expand_as(routes)

        denominator = (
            1.0 - self_retention
        ).unsqueeze(-1)
        safe_denominator = torch.clamp(
            denominator,
            min=1e-12,
        )
        peer_routes = (
            routes
            - self_retention.unsqueeze(-1)
            * identity
        ) / safe_denominator
        peer_routes = torch.where(
            denominator > 1e-12,
            peer_routes,
            identity,
        )
        peer_routes = torch.clamp(
            peer_routes,
            min=0.0,
        )
        peer_routes = peer_routes / (
            peer_routes.sum(
                dim=-1,
                keepdim=True,
            )
            + 1e-12
        )
    else:
        num_clients = peer_routes.size(-1)
        identity = torch.eye(
            num_clients,
            device=peer_routes.device,
            dtype=peer_routes.dtype,
        ).unsqueeze(0).expand_as(peer_routes)

    decoupled_routes = (
        decoupled_retention.unsqueeze(-1)
        * identity
        + (
            1.0 - decoupled_retention
        ).unsqueeze(-1)
        * peer_routes
    )
    decoupled_routes = decoupled_routes / (
        decoupled_routes.sum(
            dim=-1,
            keepdim=True,
        )
        + 1e-12
    )

    diagnostics["lambda_self"] = lambda_self
    diagnostics["lambda_peer"] = lambda_peer
    diagnostics["band_lambdas"] = total_lambda
    diagnostics[
        "self_retention"
    ] = decoupled_retention

    return (
        decoupled_routes,
        total_lambda,
        diagnostics,
    )
'''


def backup(path: Path) -> None:
    destination = path.with_suffix(
        path.suffix
        + ".before_decoupled_peer_v2"
    )
    if not destination.exists():
        shutil.copy2(path, destination)
        print(f"[BACKUP] {destination}")


def split_lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def insert_after_parenthesized_block(
    text: str,
    marker: str,
    insertion: str,
    start_marker: str | None = None,
) -> str:
    source = split_lines(text)
    marker_indices = [
        index
        for index, line in enumerate(source)
        if marker in line
    ]
    if len(marker_indices) != 1:
        raise RuntimeError(
            f"Expected one marker {marker!r}, "
            f"found {len(marker_indices)}"
        )

    marker_index = marker_indices[0]
    start_index = marker_index
    if start_marker is not None:
        candidates = [
            index
            for index in range(marker_index, -1, -1)
            if start_marker in source[index]
        ]
        if not candidates:
            raise RuntimeError(
                f"Could not find start marker "
                f"{start_marker!r} before {marker!r}"
            )
        start_index = candidates[0]

    balance = 0
    started = False
    end_index = None
    for index in range(start_index, len(source)):
        line = source[index]
        balance += line.count("(")
        balance -= line.count(")")
        if "(" in line:
            started = True
        if started and balance == 0:
            end_index = index
            break

    if end_index is None:
        raise RuntimeError(
            f"Could not find end of block for {marker!r}"
        )

    source.insert(
        end_index + 1,
        insertion,
    )
    return "".join(source)


def patch_bscr_utils(text: str) -> str:
    if "_build_bscr_routing_coupled" in text:
        if "strength_mode: str = \"coupled\"" in text:
            return text
        raise RuntimeError(
            "Found renamed coupled implementation but "
            "missing the decoupled wrapper."
        )

    target = "def build_bscr_routing("
    if text.count(target) != 1:
        raise RuntimeError(
            "Expected exactly one build_bscr_routing "
            f"definition, found {text.count(target)}"
        )

    text = text.replace(
        target,
        "def _build_bscr_routing_coupled(",
        1,
    )
    text = text.rstrip() + WRAPPER + "\n"
    compile(text, "bscr_utils.py", "exec")
    return text


def find_build_call(tree: ast.AST) -> ast.Call:
    calls: list[ast.Call] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        name = None
        if isinstance(function, ast.Name):
            name = function.id
        elif isinstance(function, ast.Attribute):
            name = function.attr
        if name == "build_bscr_routing":
            calls.append(node)

    if len(calls) != 1:
        raise RuntimeError(
            "Expected one build_bscr_routing call in server.py, "
            f"found {len(calls)}"
        )
    return calls[0]


def patch_server(text: str) -> str:
    if "self.bscr_strength_mode" not in text:
        insertion = '''        self.bscr_strength_mode = str(
            getattr(
                args,
                "bscr_strength_mode",
                "coupled",
            )
        ).strip().lower()
        self.bscr_peer_lambda_max = float(
            getattr(
                args,
                "bscr_peer_lambda_max",
                0.25,
            )
        )
'''
        text = insert_after_parenthesized_block(
            text,
            marker="self.bscr_agreement_temperature =",
            insertion=insertion,
        )

    tree = ast.parse(text)
    call = find_build_call(tree)
    keyword_names = {
        keyword.arg
        for keyword in call.keywords
        if keyword.arg is not None
    }

    additions = []
    if "strength_mode" not in keyword_names:
        additions.append(
            '''                        strength_mode=(
                            self.bscr_strength_mode
                        ),
'''
        )
    if "peer_lambda_max" not in keyword_names:
        additions.append(
            '''                        peer_lambda_max=(
                            self.bscr_peer_lambda_max
                        ),
'''
        )

    if additions:
        source = split_lines(text)
        insertion_index = call.end_lineno - 1
        source.insert(
            insertion_index,
            "".join(additions),
        )
        text = "".join(source)

    compile(text, "server.py", "exec")
    return text


def patch_run_exp(text: str) -> str:
    if "--bscr_strength_mode" not in text:
        parser_insertion = '''    parser.add_argument(
        "--bscr_strength_mode",
        type=str,
        default="coupled",
        choices=[
            "coupled",
            "decoupled_peer",
        ],
    )
    parser.add_argument(
        "--bscr_peer_lambda_max",
        type=float,
        default=0.25,
    )
'''
        text = insert_after_parenthesized_block(
            text,
            marker='"--bscr_agreement_temperature"',
            start_marker="parser.add_argument(",
            insertion=parser_insertion,
        )

    if "args.bscr_strength_mode" not in text:
        mapping_insertion = '''    args.bscr_strength_mode = (
        cli.bscr_strength_mode
    )
    args.bscr_peer_lambda_max = (
        cli.bscr_peer_lambda_max
    )
'''
        text = insert_after_parenthesized_block(
            text,
            marker="args.bscr_agreement_temperature =",
            insertion=mapping_insertion,
        )

    if '"bscr_strength_mode":' not in text:
        config_insertion = '''        "bscr_strength_mode": (
            args.bscr_strength_mode
        ),
        "bscr_peer_lambda_max": (
            args.bscr_peer_lambda_max
        ),
'''
        text = insert_after_parenthesized_block(
            text,
            marker='"bscr_agreement_temperature":',
            insertion=config_insertion,
        )

    compile(text, "run_exp.py", "exec")
    return text


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Apply a wrapper-based, backward-compatible "
            "BSCR self/peer decoupling patch."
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
            raise SystemExit(
                f"Missing required file: {path}"
            )

    originals = {
        name: path.read_text(encoding="utf-8")
        for name, path in paths.items()
    }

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
        "[OK] Wrapper-based decoupled-peer "
        "patch applied."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())