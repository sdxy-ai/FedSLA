#!/usr/bin/env python3
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Iterable


CANDIDATE_FILES = [
    Path("openfgl/flcore/gcfl_plus/client.py"),
    Path("openfgl/flcore/gcfl_plus/server.py"),
    Path("openfgl/flcore/hytg_sp_gin/client.py"),
    Path("openfgl/flcore/hytg_sp_gin/server.py"),
    Path("openfgl/flcore/fedavg/client.py"),
    Path("openfgl/flcore/fedavg/server.py"),
    Path("openfgl/flcore/base.py"),
    Path("openfgl/task/graph_cls.py"),
    Path("openfgl/flcore/trainer.py"),
    Path("openfgl/utils/basic_utils.py"),
    Path("run_exp.py"),
]

IMPORTANT_METHODS = {
    "GCFLPlusClient": {
        "__init__",
        "execute",
        "send_message",
    },
    "GCFLPlusServer": {
        "__init__",
        "execute",
        "send_message",
        "get_cluster_weights",
        "compute_max_update_norm",
        "compute_mean_update_norm",
    },
    "HyTGSPGINClient": {
        "__init__",
        "execute",
        "send_message",
    },
    "HyTGSPGINServer": {
        "__init__",
        "execute",
        "send_message",
    },
    "FedAvgClient": {
        "__init__",
        "execute",
        "send_message",
    },
    "FedAvgServer": {
        "__init__",
        "execute",
        "send_message",
    },
    "GraphClsTask": {
        "__init__",
        "train",
        "evaluate",
        "load_custom_model",
    },
    "FGLTrainer": {
        "__init__",
        "train",
    },
    "BaseClient": {
        "__init__",
    },
    "BaseServer": {
        "__init__",
    },
}

TOP_LEVEL_FUNCTIONS = {
    "load_client",
    "load_server",
    "main",
}

SEARCH_TOKENS = [
    "optimizer",
    "Adam",
    "SGD",
    "zero_grad",
    "step()",
    "DataLoader",
    "shuffle=",
    "cache_graph_batches",
    "task.train",
    "task.evaluate",
    ".evaluate(",
    "load_state_dict",
    "load_global_state_dict",
    "named_parameters",
    "cluster_weights",
    "get_cluster_weights",
    "W_old",
    "dW",
    "self.W[k].data = self.W_old[k].data.clone()",
    "num_samples",
    "agg_weight",
    "sampled_clients",
    "send_message",
    "server.execute",
    "client.execute",
    "model.train()",
    "model.eval()",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def source_segment(
    lines: list[str],
    node: ast.AST,
) -> str:
    lineno = int(getattr(node, "lineno"))
    end_lineno = int(getattr(node, "end_lineno"))
    return "\n".join(
        f"{index:04d}: {lines[index - 1]}"
        for index in range(
            lineno,
            end_lineno + 1,
        )
    )


def interesting_nodes(
    tree: ast.Module,
) -> list[tuple[str, ast.AST]]:
    output: list[tuple[str, ast.AST]] = []

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            wanted = IMPORTANT_METHODS.get(
                node.name,
                set(),
            )

            for child in node.body:
                if (
                    isinstance(
                        child,
                        (
                            ast.FunctionDef,
                            ast.AsyncFunctionDef,
                        ),
                    )
                    and (
                        child.name in wanted
                        or (
                            node.name
                            in {
                                "HyTGSPGINClient",
                                "HyTGSPGINServer",
                                "FedAvgClient",
                                "FedAvgServer",
                            }
                            and child.name
                            in {
                                "__init__",
                                "execute",
                                "send_message",
                            }
                        )
                    )
                ):
                    output.append(
                        (
                            f"{node.name}.{child.name}",
                            child,
                        )
                    )

        elif (
            isinstance(
                node,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                ),
            )
            and node.name
            in TOP_LEVEL_FUNCTIONS
        ):
            output.append(
                (node.name, node)
            )

    return output


def line_matches(
    lines: Iterable[str],
) -> list[str]:
    output = []

    for index, line in enumerate(
        lines,
        start=1,
    ):
        if any(
            token in line
            for token in SEARCH_TOKENS
        ):
            output.append(
                f"{index:04d}: {line}"
            )

    return output


def class_inventory(
    tree: ast.Module,
) -> list[dict]:
    inventory = []

    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue

        inventory.append({
            "class": node.name,
            "bases": [
                ast.unparse(base)
                for base in node.bases
            ],
            "methods": [
                child.name
                for child in node.body
                if isinstance(
                    child,
                    (
                        ast.FunctionDef,
                        ast.AsyncFunctionDef,
                    ),
                )
            ],
        })

    return inventory


def manifest_hashes() -> dict[str, set[str]]:
    root = Path(
        "results/gcfl_pairv2_manifests"
    )
    output: dict[str, set[str]] = {}

    if not root.is_dir():
        return output

    for path in root.rglob("sha256.txt"):
        for line in path.read_text(
            encoding="utf-8",
        ).splitlines():
            parts = line.split(
                maxsplit=1,
            )

            if len(parts) != 2:
                continue

            digest, filename = parts
            output.setdefault(
                filename.strip(),
                set(),
            ).add(
                digest.strip()
            )

    return output


def main() -> None:
    output_dir = Path(
        "results/analysis_gcfl_alpha0_actual_paths"
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = [
        "=" * 150,
        "GCFL+ VS ALPHA0 ACTUAL CODE-PATH AUDIT",
        "=" * 150,
    ]
    structured = {
        "files": [],
        "pairv2_manifest_hashes": {},
    }

    manifests = manifest_hashes()
    structured[
        "pairv2_manifest_hashes"
    ] = {
        key: sorted(values)
        for key, values
        in manifests.items()
    }

    report.extend([
        "",
        "PAIRV2 MANIFEST HASH CONSISTENCY",
        "-" * 150,
    ])

    for path in CANDIDATE_FILES:
        if not path.is_file():
            continue

        current = sha256(path)
        recorded = sorted(
            manifests.get(
                str(path),
                set(),
            )
        )

        if not recorded:
            state = "NOT_RECORDED"
        elif recorded == [current]:
            state = "MATCH"
        else:
            state = "MISMATCH"

        report.append(
            f"{state:12s} {path} "
            f"current={current} "
            f"recorded={recorded}"
        )

    for path in CANDIDATE_FILES:
        report.extend([
            "",
            "=" * 150,
            f"FILE: {path}",
            "=" * 150,
        ])

        if not path.is_file():
            report.append("[MISSING]")
            structured["files"].append({
                "path": str(path),
                "missing": True,
            })
            continue

        source = path.read_text(
            encoding="utf-8",
        )
        lines = source.splitlines()
        tree = ast.parse(
            source,
            filename=str(path),
        )

        inventory = class_inventory(
            tree
        )
        file_record = {
            "path": str(path),
            "sha256": sha256(path),
            "classes": inventory,
            "segments": [],
            "token_matches": line_matches(
                lines
            ),
        }

        report.append(
            f"sha256={file_record['sha256']}"
        )
        report.append(
            "classes="
            + json.dumps(
                inventory,
                ensure_ascii=False,
            )
        )

        for name, node in interesting_nodes(
            tree
        ):
            segment = source_segment(
                lines,
                node,
            )
            file_record[
                "segments"
            ].append({
                "name": name,
                "source": segment,
            })
            report.extend([
                "",
                f"--- {name} ---",
                segment,
            ])

        report.extend([
            "",
            "--- SEARCH TOKEN MATCHES ---",
            *file_record[
                "token_matches"
            ],
        ])
        structured["files"].append(
            file_record
        )

    text = "\n".join(report) + "\n"
    report_path = (
        output_dir / "source_audit.txt"
    )
    json_path = (
        output_dir / "source_audit.json"
    )

    report_path.write_text(
        text,
        encoding="utf-8",
    )
    json_path.write_text(
        json.dumps(
            structured,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(text)
    print("Saved:", report_path)
    print("Saved:", json_path)


if __name__ == "__main__":
    main()
