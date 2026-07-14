#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import shutil
from pathlib import Path


NEW_SPLIT_CLUSTERS = r'''    def _split_clusters(self, messages):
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
                weighted_child_dispersion = (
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

            if relative_gain < self.split_gain_min:
                rejected_count += 1
                rejected_records.append(
                    {
                        "parent": cluster,
                        "first": first,
                        "second": second,
                        "parent_dispersion": float(
                            parent_dispersion
                        ),
                        "child_dispersions": [
                            float(value)
                            for value
                            in child_dispersions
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
                )
                new_clusters.append(cluster)
                continue

            new_clusters.extend(
                [first, second]
            )
            available_splits -= 1
            accepted_gains.append(relative_gain)
            split_events.append(
                {
                    "parent": cluster,
                    "first": first,
                    "second": second,
                    "dispersion": float(
                        parent_dispersion
                    ),
                    "child_dispersions": [
                        float(value)
                        for value
                        in child_dispersions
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
            )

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


def find_method(
    tree: ast.Module,
    class_name: str,
    method_name: str,
) -> ast.FunctionDef:
    for node in tree.body:
        if (
            isinstance(node, ast.ClassDef)
            and node.name == class_name
        ):
            for child in node.body:
                if (
                    isinstance(
                        child,
                        ast.FunctionDef,
                    )
                    and child.name == method_name
                ):
                    return child
    raise RuntimeError(
        f"{class_name}.{method_name} not found"
    )


def insert_after_line(
    source: str,
    line_number: int,
    insertion: str,
) -> str:
    lines = source.splitlines(
        keepends=True,
    )
    lines.insert(
        line_number,
        insertion,
    )
    return "".join(lines)


def patch_server(source: str) -> str:
    tree = ast.parse(source)
    init = find_method(
        tree,
        "FedSLAHyTGServer",
        "__init__",
    )

    if "self.split_gain_min =" not in source:
        anchors = []
        for node in ast.walk(init):
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if (
                    isinstance(
                        target,
                        ast.Attribute,
                    )
                    and target.attr
                    == "split_dispersion"
                ):
                    anchors.append(node)
        if len(anchors) != 1:
            raise RuntimeError(
                "Expected one split_dispersion "
                "assignment"
            )
        insertion = '''        self.split_gain_min = float(
            getattr(
                args,
                "hytg_split_gain_min",
                0.10,
            )
        )
'''
        source = insert_after_line(
            source,
            anchors[0].end_lineno,
            insertion,
        )

    tree = ast.parse(source)
    init = find_method(
        tree,
        "FedSLAHyTGServer",
        "__init__",
    )
    if (
        "hytg_split_gain_min must be in [0,1]"
        not in source
    ):
        anchors = []
        for node in ast.walk(init):
            if (
                isinstance(node, ast.If)
                and isinstance(
                    node.test,
                    ast.Compare,
                )
                and "split_dispersion"
                in ast.unparse(node.test)
            ):
                anchors.append(node)
        if not anchors:
            raise RuntimeError(
                "split_dispersion validation "
                "was not found"
            )
        anchor = max(
            anchors,
            key=lambda node: node.end_lineno,
        )
        insertion = '''        if not 0.0 <= self.split_gain_min <= 1.0:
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
'''
        source = insert_after_line(
            source,
            anchor.end_lineno,
            insertion,
        )

    tree = ast.parse(source)
    method = find_method(
        tree,
        "FedSLAHyTGServer",
        "_split_clusters",
    )
    lines = source.splitlines(
        keepends=True,
    )
    source = (
        "".join(
            lines[:method.lineno - 1]
        )
        + NEW_SPLIT_CLUSTERS
        + "\n\n"
        + "".join(lines[method.end_lineno:])
    )

    tree = ast.parse(source)
    execute = find_method(
        tree,
        "FedSLAHyTGServer",
        "execute",
    )
    if (
        "self.hytg_summary.update("
        "self.hytg_split_diagnostics"
        not in source
    ):
        assignments = []
        for node in ast.walk(execute):
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if (
                    isinstance(
                        target,
                        ast.Attribute,
                    )
                    and target.attr
                    == "hytg_summary"
                    and isinstance(
                        node.value,
                        ast.Dict,
                    )
                ):
                    assignments.append(node)
        if len(assignments) != 1:
            raise RuntimeError(
                "Expected one execute() "
                "hytg_summary assignment"
            )
        insertion = '''        self.hytg_summary.update(
            self.hytg_split_diagnostics
        )
'''
        source = insert_after_line(
            source,
            assignments[0].end_lineno,
            insertion,
        )

    tree = ast.parse(source)
    write_snapshot = find_method(
        tree,
        "FedSLAHyTGServer",
        "_write_snapshot",
    )
    if '"rejected_splits":' not in source:
        records = []
        for node in ast.walk(write_snapshot):
            if (
                isinstance(node, ast.Assign)
                and isinstance(
                    node.value,
                    ast.Dict,
                )
                and any(
                    isinstance(target, ast.Name)
                    and target.id == "record"
                    for target in node.targets
                )
            ):
                records.append(node.value)
        if len(records) != 1:
            raise RuntimeError(
                "Expected one snapshot record dict"
            )
        dictionary = records[0]
        insertion = '''            "rejected_splits": list(
                self.hytg_rejected_splits
            ),
'''
        source = insert_after_line(
            source,
            dictionary.end_lineno - 1,
            insertion,
        )

    compile(source, "server.py", "exec")
    return source


def patch_analyzer(source: str) -> str:
    if '"split_gain": float(' not in source:
        old = '''                        "dispersion": float(
                            event["dispersion"]
                        ),
'''
        new = old + '''                        "split_gain": float(
                            event.get(
                                "split_gain",
                                float("nan"),
                            )
                        ),
                        "weighted_child_dispersion": float(
                            event.get(
                                "weighted_child_dispersion",
                                float("nan"),
                            )
                        ),
'''
        count = source.count(old)
        if count != 1:
            raise RuntimeError(
                "Could not uniquely patch split "
                "event analyzer"
            )
        source = source.replace(
            old,
            new,
            1,
        )
    compile(
        source,
        "analyze_hytg_clusters.py",
        "exec",
    )
    return source


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
    )
    args = parser.parse_args()
    repo = args.repo.resolve()

    server = (
        repo
        / "openfgl/flcore/fedsla_hytg/server.py"
    )
    analyzer = (
        repo
        / "scripts/analyze_hytg_clusters.py"
    )
    for path in [server, analyzer]:
        if not path.is_file():
            raise SystemExit(
                f"Missing file: {path}"
            )

    server_source = server.read_text(
        encoding="utf-8",
    )
    analyzer_source = analyzer.read_text(
        encoding="utf-8",
    )

    patched_server = patch_server(
        server_source
    )
    patched_analyzer = patch_analyzer(
        analyzer_source
    )

    for path, original, patched in [
        (
            server,
            server_source,
            patched_server,
        ),
        (
            analyzer,
            analyzer_source,
            patched_analyzer,
        ),
    ]:
        backup = path.with_name(
            path.name
            + ".before_hytg_v16_split_gain"
        )
        if not backup.exists():
            shutil.copy2(
                path,
                backup,
            )
            print(f"[BACKUP] {backup}")
        if patched != original:
            path.write_text(
                patched,
                encoding="utf-8",
            )
            print(f"[PATCHED] {path}")
        else:
            print(f"[UNCHANGED] {path}")

    print(
        "[OK] HyTG v1.6 split-gain "
        "quality gate installed."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())