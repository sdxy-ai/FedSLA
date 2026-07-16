#!/usr/bin/env python3
from __future__ import annotations

import ast
import hashlib
from pathlib import Path


FILES = [
    Path("openfgl/flcore/gcfl_plus/client.py"),
    Path("openfgl/flcore/gcfl_plus/server.py"),
    Path("openfgl/flcore/hytg_sp_gin/client.py"),
    Path("openfgl/flcore/hytg_sp_gin/server.py"),
    Path("openfgl/flcore/gcfl_plus_control/client.py"),
    Path("openfgl/flcore/gcfl_plus_control/server.py"),
    Path("openfgl/task/graph_cls.py"),
    Path("openfgl/utils/basic_utils.py"),
]


def digest(path: Path) -> str:
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def class_methods(path: Path) -> list[str]:
    tree = ast.parse(
        path.read_text(encoding="utf-8")
    )
    output = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, ast.FunctionDef):
                    output.append(
                        f"{node.name}.{child.name}"
                    )
    return output


def main() -> None:
    output = Path(
        "results/gcfl_alpha0_static_audit.txt"
    )
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    lines = [
        "=" * 120,
        "GCFL+ / ALPHA0 STATIC SOURCE AUDIT",
        "=" * 120,
    ]

    for path in FILES:
        if not path.is_file():
            lines.extend([
                "",
                f"[MISSING] {path}",
            ])
            continue
        lines.extend([
            "",
            f"[FILE] {path}",
            f"sha256={digest(path)}",
            "methods=",
            *[
                f"  {name}"
                for name in class_methods(path)
            ],
        ])

    checks = {
        Path(
            "openfgl/flcore/gcfl_plus/client.py"
        ): [
            'server_msg.get("round", 0)',
            "load_global_state_dict",
            '"W"',
            '"dW"',
        ],
        Path(
            "openfgl/flcore/gcfl_plus/server.py"
        ): [
            "base[key].detach() + average_delta[key]",
            "self.state_by_client",
            "self.global_state",
        ],
        Path(
            "openfgl/flcore/hytg_sp_gin/server.py"
        ): [
            "CrossDomainGIN",
            "self.global_state",
            "global_state_by_client",
            "graph_convs_only",
        ],
        Path(
            "openfgl/flcore/hytg_sp_gin/client.py"
        ): [
            "SPECTRAL_GAMMA_MAX",
            "self.spectral_enabled",
            "ProbeGIN",
            "SHARED_PREFIX",
        ],
    }

    lines.extend([
        "",
        "=" * 120,
        "TOKEN CHECKS",
        "=" * 120,
    ])
    for path, tokens in checks.items():
        lines.append(f"\n[{path}]")
        if not path.is_file():
            lines.append("MISSING")
            continue
        text = path.read_text(encoding="utf-8")
        for token in tokens:
            lines.append(
                f"{token}: "
                f"{'YES' if token in text else 'NO'}"
            )

    text = "\n".join(lines) + "\n"
    output.write_text(
        text,
        encoding="utf-8",
    )
    print(text)
    print("Saved:", output)


if __name__ == "__main__":
    main()
