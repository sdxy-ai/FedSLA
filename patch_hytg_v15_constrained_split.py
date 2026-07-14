#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import shutil
from pathlib import Path


NEW_FUNCTION = r'''def split_cluster_min_cut(
    client_ids: Sequence[int],
    distances: np.ndarray,
    min_cluster_size: int,
) -> Optional[Tuple[List[int], List[int]]]:
    # Return a valid two-way split with an explicit size constraint.
    #
    # Stoer-Wagner often returns a singleton-vs-rest partition for complete
    # similarity graphs. The previous implementation rejected that result and
    # therefore never split the cluster. This version uses a normalized-
    # Laplacian spectral ordering and evaluates every valid cut point,
    # guaranteeing that both child clusters satisfy min_cluster_size.
    ids = [int(value) for value in client_ids]
    size = len(ids)
    minimum = int(min_cluster_size)

    if minimum < 1:
        raise ValueError(
            "min_cluster_size must be positive"
        )
    if size < 2 * minimum:
        return None
    if distances.shape != (size, size):
        raise ValueError(
            "Distance matrix shape does not match client_ids"
        )
    if not np.isfinite(distances).all():
        raise ValueError(
            "Distance matrix contains non-finite values"
        )

    symmetric = 0.5 * (
        distances.astype(np.float64)
        + distances.astype(np.float64).T
    )
    np.fill_diagonal(symmetric, 0.0)

    positive = symmetric[symmetric > 1e-12]
    if positive.size == 0:
        return None

    scale = float(np.median(positive))
    scale = max(scale, 1e-12)

    similarity = np.exp(-symmetric / scale)
    np.fill_diagonal(similarity, 0.0)
    similarity = 0.5 * (
        similarity + similarity.T
    )

    degrees = similarity.sum(axis=1)
    if np.any(degrees <= 1e-12):
        return None

    inverse_sqrt = 1.0 / np.sqrt(
        np.maximum(degrees, 1e-12)
    )
    normalized_laplacian = (
        np.eye(size, dtype=np.float64)
        - (
            inverse_sqrt[:, None]
            * similarity
            * inverse_sqrt[None, :]
        )
    )

    _, eigenvectors = np.linalg.eigh(
        normalized_laplacian
    )
    if eigenvectors.shape[1] < 2:
        return None

    fiedler = eigenvectors[:, 1]
    order = np.argsort(
        fiedler,
        kind="mergesort",
    )

    best = None
    best_key = None

    for cut_position in range(
        minimum,
        size - minimum + 1,
    ):
        left_index = order[:cut_position]
        right_index = order[cut_position:]

        cut_weight = float(
            similarity[
                np.ix_(left_index, right_index)
            ].sum()
        )
        left_volume = float(
            degrees[left_index].sum()
        )
        right_volume = float(
            degrees[right_index].sum()
        )
        if (
            left_volume <= 1e-12
            or right_volume <= 1e-12
        ):
            continue

        normalized_cut = (
            cut_weight / left_volume
            + cut_weight / right_volume
        )
        balance_penalty = abs(
            len(left_index) - len(right_index)
        ) / float(size)

        key = (
            float(normalized_cut),
            float(balance_penalty),
            int(cut_position),
        )
        if best_key is None or key < best_key:
            best_key = key
            best = (
                sorted(
                    ids[int(index)]
                    for index in left_index
                ),
                sorted(
                    ids[int(index)]
                    for index in right_index
                ),
            )

    if best is None:
        return None

    first, second = best
    if (
        len(first) < minimum
        or len(second) < minimum
    ):
        raise RuntimeError(
            "Constrained spectral split violated "
            "min_cluster_size"
        )
    if sorted(first + second) != sorted(ids):
        raise RuntimeError(
            "Constrained spectral split lost or duplicated clients"
        )

    return first, second
'''


def find_function(
    tree: ast.Module,
    name: str,
) -> ast.FunctionDef:
    for node in tree.body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == name
        ):
            return node
    raise RuntimeError(
        f"Function {name!r} not found"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
    )
    args = parser.parse_args()

    path = (
        args.repo.resolve()
        / "openfgl/flcore/fedsla_hytg/utils.py"
    )
    if not path.is_file():
        raise SystemExit(f"Missing file: {path}")

    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    function = find_function(
        tree,
        "split_cluster_min_cut",
    )

    lines = source.splitlines(keepends=True)
    start = function.lineno - 1
    end = function.end_lineno

    patched = (
        "".join(lines[:start])
        + NEW_FUNCTION
        + "\n\n"
        + "".join(lines[end:])
    )

    compile(patched, str(path), "exec")

    backup = path.with_name(
        path.name + ".before_hytg_v15_split"
    )
    if not backup.exists():
        shutil.copy2(path, backup)
        print(f"[BACKUP] {backup}")

    path.write_text(
        patched,
        encoding="utf-8",
    )
    print(f"[PATCHED] {path}")
    print(
        "[OK] HyTG v1.5 constrained spectral "
        "split installed."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())