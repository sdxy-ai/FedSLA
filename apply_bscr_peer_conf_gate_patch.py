#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def replace_once(
    text: str,
    old: str,
    new: str,
    label: str,
) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"{label}: expected exactly one match, found {count}"
        )
    return text.replace(old, new, 1)


def backup(path: Path) -> None:
    destination = path.with_suffix(
        path.suffix + ".before_peer_conf_gate"
    )
    if not destination.exists():
        shutil.copy2(path, destination)
        print(f"[BACKUP] {destination}")


def patch_bscr_utils(text: str) -> str:
    if "peer_conf_threshold: float = " not in text:
        text = replace_once(
            text,
            '''    peer_lambda_max: float = 0.25,
    **kwargs,
):
''',
            '''    peer_lambda_max: float = 0.25,
    peer_conf_threshold: float = 0.0,
    **kwargs,
):
''',
            "wrapper signature",
        )

    if "peer_conf_threshold must be in [0,1]" not in text:
        text = replace_once(
            text,
            '''    if float(peer_lambda_max) < 0.0:
        raise ValueError(
            "peer_lambda_max must be non-negative"
        )

    routes, band_lambdas, diagnostics = (
''',
            '''    if float(peer_lambda_max) < 0.0:
        raise ValueError(
            "peer_lambda_max must be non-negative"
        )
    if not 0.0 <= float(peer_conf_threshold) <= 1.0:
        raise ValueError(
            "peer_conf_threshold must be in [0,1]"
        )

    routes, band_lambdas, diagnostics = (
''',
            "wrapper validation",
        )

    if 'diagnostics["peer_conf_gate"]' not in text:
        text = replace_once(
            text,
            '''    eligible = band_lambdas > 0.0
    if bool(kwargs.get("warmup_active", False)):
        eligible = torch.zeros_like(
            eligible,
            dtype=torch.bool,
        )

    lambda_peer = (
''',
            '''    eligible = band_lambdas > 0.0
    confidence_gate = (
        confidence >= float(peer_conf_threshold)
    )
    eligible = eligible & confidence_gate
    if bool(kwargs.get("warmup_active", False)):
        eligible = torch.zeros_like(
            eligible,
            dtype=torch.bool,
        )

    diagnostics["peer_conf_gate"] = (
        confidence_gate.to(
            dtype=confidence.dtype,
        )
    )

    lambda_peer = (
''',
            "confidence gate",
        )

    compile(text, "bscr_utils.py", "exec")
    return text


def patch_server(text: str) -> str:
    if "self.bscr_peer_conf_threshold" not in text:
        text = replace_once(
            text,
            '''        self.bscr_peer_lambda_max = float(
            getattr(
                args,
                "bscr_peer_lambda_max",
                0.25,
            )
        )
        self.bscr_warmup_rounds = int(
''',
            '''        self.bscr_peer_lambda_max = float(
            getattr(
                args,
                "bscr_peer_lambda_max",
                0.25,
            )
        )
        self.bscr_peer_conf_threshold = float(
            getattr(
                args,
                "bscr_peer_conf_threshold",
                0.0,
            )
        )
        self.bscr_warmup_rounds = int(
''',
            "server attribute",
        )

    if "peer_conf_threshold=(" not in text:
        text = replace_once(
            text,
            '''                        peer_lambda_max=(
                            self.bscr_peer_lambda_max
                        ),
                    )
''',
            '''                        peer_lambda_max=(
                            self.bscr_peer_lambda_max
                        ),
                        peer_conf_threshold=(
                            self.bscr_peer_conf_threshold
                        ),
                    )
''',
            "server build call",
        )

    compile(text, "server.py", "exec")
    return text


def patch_run_exp(text: str) -> str:
    if "--bscr_peer_conf_threshold" not in text:
        text = replace_once(
            text,
            '''    parser.add_argument(
        "--bscr_peer_lambda_max",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--bscr_warmup_rounds",
''',
            '''    parser.add_argument(
        "--bscr_peer_lambda_max",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--bscr_peer_conf_threshold",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--bscr_warmup_rounds",
''',
            "run_exp parser",
        )

    if "args.bscr_peer_conf_threshold" not in text:
        text = replace_once(
            text,
            '''    args.bscr_peer_lambda_max = (
        cli.bscr_peer_lambda_max
    )
    args.bscr_warmup_rounds = cli.bscr_warmup_rounds
''',
            '''    args.bscr_peer_lambda_max = (
        cli.bscr_peer_lambda_max
    )
    args.bscr_peer_conf_threshold = (
        cli.bscr_peer_conf_threshold
    )
    args.bscr_warmup_rounds = cli.bscr_warmup_rounds
''',
            "run_exp mapping",
        )

    if '"bscr_peer_conf_threshold":' not in text:
        text = replace_once(
            text,
            '''        "bscr_peer_lambda_max": (
            args.bscr_peer_lambda_max
        ),
        "bscr_warmup_rounds": args.bscr_warmup_rounds,
''',
            '''        "bscr_peer_lambda_max": (
            args.bscr_peer_lambda_max
        ),
        "bscr_peer_conf_threshold": (
            args.bscr_peer_conf_threshold
        ),
        "bscr_warmup_rounds": args.bscr_warmup_rounds,
''',
            "run_exp config",
        )

    compile(text, "run_exp.py", "exec")
    return text


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
    )
    args = parser.parse_args()
    repo = args.repo.resolve()

    paths = {
        "bscr_utils": (
            repo / "openfgl/flcore/fedsla/bscr_utils.py"
        ),
        "server": (
            repo / "openfgl/flcore/fedsla/server.py"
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

    print("[OK] Peer-confidence gate patch applied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())