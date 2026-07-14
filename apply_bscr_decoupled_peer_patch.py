#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"{label}: expected exactly one match, found {count}"
        )
    return text.replace(old, new, 1)


def backup(path: Path) -> None:
    dst = path.with_suffix(path.suffix + ".before_decoupled_peer")
    if not dst.exists():
        shutil.copy2(path, dst)
        print(f"[BACKUP] {dst}")


def patch_bscr_utils(text: str) -> str:
    if "strength_mode: str = " not in text:
        text = replace_once(
            text,
            '''    agreement_temperature: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
''',
            '''    agreement_temperature: float = 0.25,
    strength_mode: str = "coupled",
    peer_lambda_max: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
''',
            "build_bscr_routing signature",
        )

    if "resolved_strength_mode =" not in text:
        pattern = re.compile(
            r'''(\s+if float\(agreement_temperature\) <= 0\.0:\n'''
            r'''\s+raise ValueError\(\n'''
            r'''\s+"agreement_temperature must be positive"\n'''
            r'''\s+\)\n)'''
        )
        match = pattern.search(text)
        if not match:
            raise RuntimeError(
                "Could not locate agreement_temperature validation"
            )
        insertion = match.group(1) + '''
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
'''
        text = text[:match.start()] + insertion + text[match.end():]

    if '"lambda_self": zeros' not in text:
        text = replace_once(
            text,
            '''            "agreement_gate": zeros,
            "self_retention": torch.ones_like(zeros),
''',
            '''            "agreement_gate": zeros,
            "lambda_self": zeros,
            "lambda_peer": zeros,
            "self_retention": torch.ones_like(zeros),
''',
            "single-client diagnostics",
        )

    if "lambda_selfs = []" not in text:
        text = replace_once(
            text,
            '''    agreement_gates = []
    self_retentions = []
''',
            '''    agreement_gates = []
    lambda_selfs = []
    lambda_peers = []
    self_retentions = []
''',
            "diagnostic lists",
        )

    if 'resolved_strength_mode == "decoupled_peer"' not in text:
        marker = "        routes.append(route)\n"
        if text.count(marker) != 1:
            raise RuntimeError(
                "Expected exactly one routes.append(route) marker"
            )
        block = '''        # Preserve the original Hard-BSCR self
        # contribution, then add a separately gated peer term.
        if resolved_strength_mode == "decoupled_peer":
            coupled_lambda = route_lambda
            lambda_self = coupled_lambda * self_retention

            if warmup_active:
                lambda_peer = torch.zeros_like(
                    coupled_lambda
                )
            else:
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

            route_lambda = lambda_self + lambda_peer
            decoupled_retention = torch.where(
                route_lambda > 1e-12,
                lambda_self / (route_lambda + 1e-12),
                torch.ones_like(route_lambda),
            )
            decoupled_retention = torch.clamp(
                decoupled_retention,
                min=0.0,
                max=1.0,
            )
            route = (
                decoupled_retention.unsqueeze(1) * identity
                + (
                    1.0 - decoupled_retention
                ).unsqueeze(1) * peer_routes
            )
            route = route / (
                route.sum(dim=1, keepdim=True) + 1e-12
            )
            self_retention = decoupled_retention
        else:
            lambda_self = route_lambda * self_retention
            lambda_peer = (
                route_lambda * (1.0 - self_retention)
            )

'''
        text = text.replace(marker, block + marker, 1)

    if "lambda_selfs.append(lambda_self)" not in text:
        text = replace_once(
            text,
            '''        agreement_gates.append(
            agreement_gate_value
        )
        self_retentions.append(self_retention)
''',
            '''        agreement_gates.append(
            agreement_gate_value
        )
        lambda_selfs.append(lambda_self)
        lambda_peers.append(lambda_peer)
        self_retentions.append(self_retention)
''',
            "diagnostic append",
        )

    if '"lambda_self": torch.stack' not in text:
        text = replace_once(
            text,
            '''        "agreement_gate": torch.stack(
            agreement_gates,
            dim=0,
        ),
        "self_retention": torch.stack(self_retentions, dim=0),
''',
            '''        "agreement_gate": torch.stack(
            agreement_gates,
            dim=0,
        ),
        "lambda_self": torch.stack(
            lambda_selfs,
            dim=0,
        ),
        "lambda_peer": torch.stack(
            lambda_peers,
            dim=0,
        ),
        "self_retention": torch.stack(self_retentions, dim=0),
''',
            "diagnostics dictionary",
        )

    compile(text, "bscr_utils.py", "exec")
    return text


def patch_server(text: str) -> str:
    if "self.bscr_strength_mode" not in text:
        text = replace_once(
            text,
            '''        self.bscr_agreement_temperature = float(
            getattr(
                args,
                "bscr_agreement_temperature",
                0.25,
            )
        )
        self.bscr_warmup_rounds = int(
''',
            '''        self.bscr_agreement_temperature = float(
            getattr(
                args,
                "bscr_agreement_temperature",
                0.25,
            )
        )
        self.bscr_strength_mode = str(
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
        self.bscr_warmup_rounds = int(
''',
            "server attributes",
        )

    if "Unsupported bscr_strength_mode" not in text:
        text = replace_once(
            text,
            '''        if self.bscr_agreement_temperature <= 0.0:
            raise ValueError(
                "bscr_agreement_temperature "
                "must be positive"
            )
        if self.bscr_classifier_route not in [
''',
            '''        if self.bscr_agreement_temperature <= 0.0:
            raise ValueError(
                "bscr_agreement_temperature "
                "must be positive"
            )
        if self.bscr_strength_mode not in [
            "coupled",
            "decoupled_peer",
        ]:
            raise ValueError(
                "Unsupported bscr_strength_mode"
            )
        if self.bscr_peer_lambda_max < 0.0:
            raise ValueError(
                "bscr_peer_lambda_max must be non-negative"
            )
        if self.bscr_classifier_route not in [
''',
            "server validation",
        )

    if "strength_mode=(" not in text:
        text = replace_once(
            text,
            '''                        agreement_temperature=(
                            self.bscr_agreement_temperature
                        ),
                    )
''',
            '''                        agreement_temperature=(
                            self.bscr_agreement_temperature
                        ),
                        strength_mode=(
                            self.bscr_strength_mode
                        ),
                        peer_lambda_max=(
                            self.bscr_peer_lambda_max
                        ),
                    )
''',
            "server build call",
        )

    if "bscr_lambda_peer_mean" not in text:
        marker = '''                self.supa_summary[
                    "bscr_agreement_gate_mean"
                ] = float(
                    bscr_diagnostics[
                        "agreement_gate"
                    ].mean().item()
                )
'''
        if marker not in text:
            raise RuntimeError(
                "Could not locate BSCR agreement summary marker"
            )
        insertion = marker + '''                self.supa_summary[
                    "bscr_lambda_self_mean"
                ] = float(
                    bscr_diagnostics[
                        "lambda_self"
                    ].mean().item()
                )
                self.supa_summary[
                    "bscr_lambda_peer_mean"
                ] = float(
                    bscr_diagnostics[
                        "lambda_peer"
                    ].mean().item()
                )
'''
        text = text.replace(marker, insertion, 1)

    compile(text, "server.py", "exec")
    return text


def patch_run_exp(text: str) -> str:
    if "--bscr_strength_mode" not in text:
        text = replace_once(
            text,
            '''    parser.add_argument(
        "--bscr_agreement_temperature",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--bscr_warmup_rounds",
''',
            '''    parser.add_argument(
        "--bscr_agreement_temperature",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--bscr_strength_mode",
        type=str,
        default="coupled",
        choices=["coupled", "decoupled_peer"],
    )
    parser.add_argument(
        "--bscr_peer_lambda_max",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--bscr_warmup_rounds",
''',
            "run_exp parser",
        )

    if "args.bscr_strength_mode" not in text:
        text = replace_once(
            text,
            '''    args.bscr_agreement_temperature = (
        cli.bscr_agreement_temperature
    )
    args.bscr_warmup_rounds = cli.bscr_warmup_rounds
''',
            '''    args.bscr_agreement_temperature = (
        cli.bscr_agreement_temperature
    )
    args.bscr_strength_mode = (
        cli.bscr_strength_mode
    )
    args.bscr_peer_lambda_max = (
        cli.bscr_peer_lambda_max
    )
    args.bscr_warmup_rounds = cli.bscr_warmup_rounds
''',
            "run_exp mapping",
        )

    if '"bscr_strength_mode":' not in text:
        text = replace_once(
            text,
            '''        "bscr_agreement_temperature": (
            args.bscr_agreement_temperature
        ),
        "bscr_warmup_rounds": args.bscr_warmup_rounds,
''',
            '''        "bscr_agreement_temperature": (
            args.bscr_agreement_temperature
        ),
        "bscr_strength_mode": (
            args.bscr_strength_mode
        ),
        "bscr_peer_lambda_max": (
            args.bscr_peer_lambda_max
        ),
        "bscr_warmup_rounds": args.bscr_warmup_rounds,
''',
            "run_exp config print",
        )

    compile(text, "run_exp.py", "exec")
    return text


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("."))
    args = parser.parse_args()
    repo = args.repo.resolve()

    paths = {
        "bscr_utils": repo / "openfgl/flcore/fedsla/bscr_utils.py",
        "server": repo / "openfgl/flcore/fedsla/server.py",
        "run_exp": repo / "run_exp.py",
    }
    for path in paths.values():
        if not path.is_file():
            raise SystemExit(f"Missing required file: {path}")

    originals = {
        name: path.read_text(encoding="utf-8")
        for name, path in paths.items()
    }
    patched = {
        "bscr_utils": patch_bscr_utils(originals["bscr_utils"]),
        "server": patch_server(originals["server"]),
        "run_exp": patch_run_exp(originals["run_exp"]),
    }

    for path in paths.values():
        backup(path)
    for name, path in paths.items():
        path.write_text(patched[name], encoding="utf-8")
        print(f"[PATCHED] {path}")

    print("[OK] Decoupled peer-strength patch applied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())