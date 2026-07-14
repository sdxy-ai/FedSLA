#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import shutil
from pathlib import Path


NEW_SPLIT_METHOD = '''    def _split_clusters(self, messages):
        available_splits = max(
            0,
            self.max_clusters
            - len(self.cluster_indices),
        )
        new_clusters: List[List[int]] = []
        split_events = []
        dispersions = []

        candidate_count = 0
        rejected_count = 0
        accepted_gains: List[float] = []
        rejected_records = []

        for cluster in self.cluster_indices:
            cluster = sorted(
                int(value)
                for value in cluster
            )
            deltas, counts = self._cluster_deltas(
                cluster,
                messages,
            )
            parent_dispersion = update_dispersion(
                deltas,
                counts,
            )
            dispersions.append(parent_dispersion)

            candidate_split = None
            if (
                available_splits > 0
                and self._can_split(cluster)
                and parent_dispersion
                >= self.split_dispersion
            ):
                distances = pairwise_dtw(
                    cluster,
                    self.signature_history,
                    sequence_length=self.seq_length,
                    standardize=self.standardize,
                )
                candidate_split = split_cluster_min_cut(
                    cluster,
                    distances,
                    min_cluster_size=self.min_cluster_size,
                )

            if candidate_split is None:
                new_clusters.append(cluster)
                continue

            candidate_count += 1
            first, second = candidate_split

            child_dispersions = []
            child_weights = []
            for child in [first, second]:
                child_deltas, child_counts = (
                    self._cluster_deltas(
                        child,
                        messages,
                    )
                )
                child_dispersions.append(
                    update_dispersion(
                        child_deltas,
                        child_counts,
                    )
                )
                child_weights.append(
                    float(
                        sum(
                            int(
                                messages[client_id][
                                    "num_samples"
                                ]
                            )
                            for client_id in child
                        )
                    )
                )

            total_weight = float(
                sum(child_weights)
            )
            if total_weight <= 0.0:
                weighted_child_dispersion = float(
                    parent_dispersion
                )
            else:
                weighted_child_dispersion = float(
                    sum(
                        weight * value
                        for weight, value in zip(
                            child_weights,
                            child_dispersions,
                        )
                    )
                    / total_weight
                )

            absolute_gain = float(
                parent_dispersion
                - weighted_child_dispersion
            )
            relative_gain = float(
                absolute_gain
                / max(parent_dispersion, 1e-12)
            )

            event = {
                "parent": cluster,
                "first": first,
                "second": second,
                "dispersion": float(
                    parent_dispersion
                ),
                "child_dispersions": [
                    float(value)
                    for value in child_dispersions
                ],
                "weighted_child_dispersion": float(
                    weighted_child_dispersion
                ),
                "split_gain": float(
                    relative_gain
                ),
                "required_gain": float(
                    self.split_gain_min
                ),
            }

            if relative_gain < self.split_gain_min:
                rejected_count += 1
                rejected_records.append(event)
                new_clusters.append(cluster)

                # Require a fresh temporal window before reconsidering
                # the same rejected split.
                for client_id in cluster:
                    self.signature_history[
                        client_id
                    ] = []
                continue

            new_clusters.extend(
                [first, second]
            )
            available_splits -= 1
            accepted_gains.append(relative_gain)
            split_events.append(event)

            # Require a fresh temporal window before splitting either
            # child cluster again.
            for client_id in cluster:
                self.signature_history[
                    client_id
                ] = []

        self.cluster_indices = new_clusters
        self.hytg_split_diagnostics = {
            "hytg_split_candidate_count": float(
                candidate_count
            ),
            "hytg_split_rejected_count": float(
                rejected_count
            ),
            "hytg_split_gain_mean": float(
                np.mean(accepted_gains)
                if accepted_gains
                else 0.0
            ),
            "hytg_split_gain_min_required": float(
                self.split_gain_min
            ),
        }
        self.hytg_rejected_splits = (
            rejected_records
        )
        return split_events, dispersions
'''


def find_class(
    tree: ast.Module,
    name: str,
) -> ast.ClassDef:
    for node in tree.body:
        if (
            isinstance(node, ast.ClassDef)
            and node.name == name
        ):
            return node
    raise RuntimeError(
        f"Class {name!r} not found"
    )


def find_method(
    tree: ast.Module,
    class_name: str,
    method_name: str,
) -> ast.FunctionDef:
    cls = find_class(tree, class_name)
    for node in cls.body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == method_name
        ):
            return node
    raise RuntimeError(
        f"{class_name}.{method_name} not found"
    )


def assigned_attr(node: ast.Assign) -> str | None:
    for target in node.targets:
        if isinstance(target, ast.Attribute):
            return target.attr
    return None


def assigned_name(node: ast.Assign) -> str | None:
    for target in node.targets:
        if isinstance(target, ast.Name):
            return target.id
    return None


def insert_after(
    source: str,
    node: ast.AST,
    insertion: str,
) -> str:
    lines = source.splitlines(
        keepends=True,
    )
    lines.insert(
        node.end_lineno,
        insertion,
    )
    return "".join(lines)


def insert_before(
    source: str,
    node: ast.AST,
    insertion: str,
) -> str:
    lines = source.splitlines(
        keepends=True,
    )
    lines.insert(
        node.lineno - 1,
        insertion,
    )
    return "".join(lines)


def replace_method(
    source: str,
    node: ast.FunctionDef,
    replacement: str,
) -> str:
    lines = source.splitlines(
        keepends=True,
    )
    return (
        "".join(
            lines[: node.lineno - 1]
        )
        + replacement
        + "\n\n"
        + "".join(
            lines[node.end_lineno :]
        )
    )


def patch_server(source: str) -> str:
    class_name = "FedSLAHyTGServer"

    if "self.split_gain_min =" not in source:
        tree = ast.parse(source)
        init = find_method(
            tree,
            class_name,
            "__init__",
        )
        anchors = [
            node
            for node in ast.walk(init)
            if (
                isinstance(node, ast.Assign)
                and assigned_attr(node)
                == "split_dispersion"
            )
        ]
        if len(anchors) != 1:
            raise RuntimeError(
                "Expected one self.split_dispersion "
                f"assignment, found {len(anchors)}"
            )
        source = insert_after(
            source,
            anchors[0],
            '''        self.split_gain_min = float(
            getattr(
                args,
                "hytg_split_gain_min",
                0.10,
            )
        )
''',
        )

    if (
        "self.hytg_split_diagnostics ="
        not in source
    ):
        tree = ast.parse(source)
        init = find_method(
            tree,
            class_name,
            "__init__",
        )
        summaries = [
            node
            for node in ast.walk(init)
            if (
                isinstance(node, ast.Assign)
                and assigned_attr(node)
                == "hytg_summary"
            )
        ]
        if len(summaries) != 1:
            raise RuntimeError(
                "Expected one initial hytg_summary "
                f"assignment, found {len(summaries)}"
            )
        source = insert_before(
            source,
            summaries[0],
            '''        if not 0.0 <= self.split_gain_min <= 1.0:
            raise ValueError(
                "hytg_split_gain_min must be in [0,1]"
            )
        self.hytg_split_diagnostics = {
            "hytg_split_candidate_count": 0.0,
            "hytg_split_rejected_count": 0.0,
            "hytg_split_gain_mean": 0.0,
            "hytg_split_gain_min_required": float(
                self.split_gain_min
            ),
        }
        self.hytg_rejected_splits = []

''',
        )

    tree = ast.parse(source)
    split_method = find_method(
        tree,
        class_name,
        "_split_clusters",
    )
    current_split_source = (
        ast.get_source_segment(
            source,
            split_method,
        )
        or ""
    )
    if (
        "weighted_child_dispersion"
        not in current_split_source
    ):
        source = replace_method(
            source,
            split_method,
            NEW_SPLIT_METHOD,
        )

    if (
        "self.hytg_summary.update("
        not in source
    ):
        tree = ast.parse(source)
        execute = find_method(
            tree,
            class_name,
            "execute",
        )
        assignments = [
            node
            for node in ast.walk(execute)
            if (
                isinstance(node, ast.Assign)
                and assigned_attr(node)
                == "hytg_summary"
                and isinstance(
                    node.value,
                    ast.Dict,
                )
            )
        ]
        if len(assignments) != 1:
            raise RuntimeError(
                "Expected one execute hytg_summary "
                f"dict assignment, found {len(assignments)}"
            )
        source = insert_after(
            source,
            assignments[0],
            '''        self.hytg_summary.update(
            self.hytg_split_diagnostics
        )

''',
        )

    if '"rejected_splits"' not in source:
        tree = ast.parse(source)
        writer = find_method(
            tree,
            class_name,
            "_write_snapshot",
        )
        records = [
            node
            for node in ast.walk(writer)
            if (
                isinstance(node, ast.Assign)
                and assigned_name(node)
                == "record"
                and isinstance(
                    node.value,
                    ast.Dict,
                )
            )
        ]
        if len(records) != 1:
            raise RuntimeError(
                "Expected one record dictionary "
                f"assignment, found {len(records)}"
            )
        source = insert_after(
            source,
            records[0],
            '''        record["rejected_splits"] = list(
            self.hytg_rejected_splits
        )
        record["split_diagnostics"] = dict(
            self.hytg_split_diagnostics
        )
''',
        )

    compile(
        source,
        "server.py",
        "exec",
    )
    return source


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Install the robust HyTG split-gain "
            "quality gate."
        )
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
    )
    args = parser.parse_args()

    path = (
        args.repo.resolve()
        / "openfgl/flcore/fedsla_hytg/server.py"
    )
    if not path.is_file():
        raise SystemExit(
            f"Missing file: {path}"
        )

    original = path.read_text(
        encoding="utf-8",
    )
    patched = patch_server(original)

    backup = path.with_name(
        path.name
        + ".before_hytg_v17_split_gain"
    )
    if not backup.exists():
        shutil.copy2(
            path,
            backup,
        )
        print(f"[BACKUP] {backup}")

    if patched == original:
        print(
            "[UNCHANGED] Split-gain gate "
            "already installed."
        )
    else:
        path.write_text(
            patched,
            encoding="utf-8",
        )
        print(f"[PATCHED] {path}")

    print(
        "[OK] HyTG v1.7 robust split-gain "
        "gate installed."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())