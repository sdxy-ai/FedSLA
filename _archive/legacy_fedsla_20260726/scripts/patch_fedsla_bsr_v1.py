#!/usr/bin/env python3
from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from typing import List


ROOT = Path(__file__).resolve().parent.parent
SERVER = ROOT / "openfgl/flcore/fedsla/server.py"
RUN_EXP = ROOT / "run_exp.py"
CLIENT = ROOT / "openfgl/flcore/fedsla/client.py"
MODEL = ROOT / "openfgl/model/fedsla_cheb.py"
TRAINER = ROOT / "openfgl/flcore/trainer.py"
BSR_UTILS = ROOT / "openfgl/flcore/fedsla/bsr_utils.py"
SERVER_METHODS_FILE = (
    ROOT / "scripts/bsr_server_methods_v1.txt"
)

BACKUP_SUFFIX = ".before_bsr_v1"


SERVER_IMPORT = """
from openfgl.flcore.fedsla.bsr_utils import (
    build_band_masks,
    build_chebyshev_response_matrix,
    combine_classifier_routes,
    compute_band_betas,
    compute_band_routes,
    parse_band_edges,
    project_chebyshev_response,
    reconstruct_chebyshev_coefficients,
    route_diversity_l1,
)
"""


SERVER_INIT = """
        self.supa_route_mode = str(
            getattr(args, "supa_route_mode", "single")
        ).strip().lower()
        self.supa_anchor_mode = str(
            getattr(args, "supa_anchor_mode", "prev_avg")
        ).strip().lower()
        self.bsr_grid_size = int(
            getattr(args, "bsr_grid_size", 21)
        )
        self.bsr_band_edges = parse_band_edges(
            getattr(
                args,
                "bsr_band_edges",
                "0,0.6666667,1.3333333,2",
            )
        )
        self.bsr_similarity = str(
            getattr(args, "bsr_similarity", "hybrid")
        ).strip().lower()
        self.bsr_direction_weight = float(
            getattr(args, "bsr_direction_weight", 0.5)
        )
        self.bsr_energy_tau = float(
            getattr(args, "bsr_energy_tau", 0.25)
        )
        self.bsr_recon_ridge = float(
            getattr(args, "bsr_recon_ridge", 0.001)
        )
        self.bsr_band_gate = bool(
            getattr(args, "bsr_band_gate", True)
        )
        self.bsr_classifier_route = str(
            getattr(
                args,
                "bsr_classifier_route",
                "energy_weighted",
            )
        ).strip().lower()

        if self.supa_route_mode not in ["single", "bsr"]:
            raise ValueError(
                "supa_route_mode must be one of "
                "['single', 'bsr']"
            )

        if self.supa_anchor_mode not in [
            "prev_avg",
            "sent",
        ]:
            raise ValueError(
                "supa_anchor_mode must be one of "
                "['prev_avg', 'sent']"
            )

        if self.bsr_grid_size < 3:
            raise ValueError(
                "bsr_grid_size must be >= 3"
            )

        if self.bsr_similarity not in [
            "energy",
            "direction",
            "hybrid",
        ]:
            raise ValueError(
                "Unsupported bsr_similarity"
            )

        if not (
            0.0
            <= self.bsr_direction_weight
            <= 1.0
        ):
            raise ValueError(
                "bsr_direction_weight must be in [0,1]"
            )

        if self.bsr_energy_tau <= 0.0:
            raise ValueError(
                "bsr_energy_tau must be > 0"
            )

        if self.bsr_recon_ridge < 0.0:
            raise ValueError(
                "bsr_recon_ridge must be >= 0"
            )

        if self.bsr_classifier_route not in [
            "global",
            "mean",
            "energy_weighted",
        ]:
            raise ValueError(
                "Unsupported bsr_classifier_route"
            )
"""


RUN_EXP_ARGUMENTS = """
    parser.add_argument(
        "--supa_route_mode",
        type=str,
        default="single",
        choices=["single", "bsr"],
    )
    parser.add_argument(
        "--supa_anchor_mode",
        type=str,
        default="prev_avg",
        choices=["prev_avg", "sent"],
    )
    parser.add_argument(
        "--bsr_grid_size",
        type=int,
        default=21,
    )
    parser.add_argument(
        "--bsr_band_edges",
        type=str,
        default="0,0.6666667,1.3333333,2",
    )
    parser.add_argument(
        "--bsr_similarity",
        type=str,
        default="hybrid",
        choices=["energy", "direction", "hybrid"],
    )
    parser.add_argument(
        "--bsr_direction_weight",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--bsr_energy_tau",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--bsr_recon_ridge",
        type=float,
        default=0.001,
    )
    parser.add_argument(
        "--bsr_band_gate",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--bsr_classifier_route",
        type=str,
        default="energy_weighted",
        choices=["global", "mean", "energy_weighted"],
    )
"""


RUN_EXP_MAPPING = """
    args.supa_route_mode = cli.supa_route_mode
    args.supa_anchor_mode = cli.supa_anchor_mode
    args.bsr_grid_size = cli.bsr_grid_size
    args.bsr_band_edges = cli.bsr_band_edges
    args.bsr_similarity = cli.bsr_similarity
    args.bsr_direction_weight = (
        cli.bsr_direction_weight
    )
    args.bsr_energy_tau = cli.bsr_energy_tau
    args.bsr_recon_ridge = cli.bsr_recon_ridge
    args.bsr_band_gate = bool(cli.bsr_band_gate)
    args.bsr_classifier_route = (
        cli.bsr_classifier_route
    )
"""


RUN_EXP_FIELDS = """
        "supa_route_mode": args.supa_route_mode,
        "supa_anchor_mode": args.supa_anchor_mode,
        "bsr_grid_size": args.bsr_grid_size,
        "bsr_band_edges": args.bsr_band_edges,
        "bsr_similarity": args.bsr_similarity,
        "bsr_direction_weight": (
            args.bsr_direction_weight
        ),
        "bsr_energy_tau": args.bsr_energy_tau,
        "bsr_recon_ridge": args.bsr_recon_ridge,
        "bsr_band_gate": args.bsr_band_gate,
        "bsr_classifier_route": (
            args.bsr_classifier_route
        ),
"""


def sha256(path: Path) -> str:
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def parse_python(
    source: str,
    path: Path,
    stage: str,
) -> ast.AST:
    try:
        return ast.parse(
            source,
            filename=str(path),
        )
    except SyntaxError as error:
        raise RuntimeError(
            f"{stage} invalid Python: "
            f"{path}:{error.lineno}: {error.msg}"
        ) from error


def backup_once(path: Path) -> None:
    backup = path.with_name(
        path.name + BACKUP_SUFFIX
    )

    if not backup.exists():
        backup.write_bytes(path.read_bytes())
        print(
            f"[BACKUP] "
            f"{backup.relative_to(ROOT)}"
        )


def find_unique_line(
    lines: List[str],
    predicate,
    description: str,
) -> int:
    matches = [
        index
        for index, line in enumerate(lines)
        if predicate(line)
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one {description}; "
            f"found {len(matches)}"
        )

    return matches[0]


def paren_delta(line: str) -> int:
    return (
        line.count("(")
        - line.count(")")
    )


def block_end(
    lines: List[str],
    start: int,
) -> int:
    balance = 0
    saw = False

    for index in range(start, len(lines)):
        if (
            "(" in lines[index]
            or ")" in lines[index]
        ):
            saw = True

        balance += paren_delta(lines[index])

        if saw and balance == 0:
            return index

    raise RuntimeError(
        f"Unclosed block at line {start + 1}"
    )


def insert_after_assignment(
    source: str,
    needle: str,
    insertion: str,
) -> str:
    lines = source.splitlines(
        keepends=True,
    )
    start = find_unique_line(
        lines,
        lambda line: needle in line,
        f"assignment containing {needle}",
    )
    end = block_end(lines, start)

    return "".join(
        lines[: end + 1]
        + insertion.splitlines(
            keepends=True,
        )
        + lines[end + 1 :]
    )


def insert_after_assignment_in_method(
    source: str,
    class_name: str,
    method_name: str,
    needle: str,
    insertion: str,
) -> str:
    """
    Insert after one parenthesized assignment inside a specific method.

    This avoids false matches elsewhere in the class, such as validation,
    helper methods, comments, or a second compatibility assignment.
    """
    tree = ast.parse(source)
    target_class = None

    for node in tree.body:
        if (
            isinstance(node, ast.ClassDef)
            and node.name == class_name
        ):
            target_class = node
            break

    if target_class is None:
        raise RuntimeError(
            f"Class {class_name!r} was not found"
        )

    target_method = None

    for node in target_class.body:
        if (
            isinstance(
                node,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                ),
            )
            and node.name == method_name
        ):
            target_method = node
            break

    if target_method is None:
        raise RuntimeError(
            f"Method {class_name}.{method_name} "
            "was not found"
        )

    lines = source.splitlines(
        keepends=True,
    )
    method_start = target_method.lineno - 1
    method_end = target_method.end_lineno

    matches = [
        index
        for index in range(
            method_start,
            method_end,
        )
        if needle in lines[index]
    ]

    if len(matches) != 1:
        line_numbers = [
            index + 1
            for index in matches
        ]
        raise RuntimeError(
            f"Expected one assignment containing "
            f"{needle!r} inside "
            f"{class_name}.{method_name}; found "
            f"{len(matches)} at lines "
            f"{line_numbers}"
        )

    start = matches[0]
    end = block_end(
        lines,
        start,
    )

    if end >= method_end:
        raise RuntimeError(
            f"Assignment block for {needle!r} "
            f"extends outside "
            f"{class_name}.{method_name}"
        )

    return "".join(
        lines[: end + 1]
        + insertion.splitlines(
            keepends=True,
        )
        + lines[end + 1 :]
    )


def insert_after_argparse_option(
    source: str,
    option_name: str,
    insertion: str,
) -> str:
    lines = source.splitlines(
        keepends=True,
    )
    option_index = find_unique_line(
        lines,
        lambda line: (
            f'"{option_name}"' in line
        ),
        f"argparse option {option_name}",
    )

    start = option_index

    while (
        start >= 0
        and not lines[start]
        .strip()
        .startswith("parser.add_argument(")
    ):
        start -= 1

    if start < 0:
        raise RuntimeError(
            f"Could not locate parser block "
            f"for {option_name}"
        )

    end = block_end(lines, start)

    return "".join(
        lines[: end + 1]
        + insertion.splitlines(
            keepends=True,
        )
        + lines[end + 1 :]
    )


def insert_after_dict_entry(
    source: str,
    key: str,
    insertion: str,
) -> str:
    lines = source.splitlines(
        keepends=True,
    )
    fields_index = find_unique_line(
        lines,
        lambda line: (
            line.strip() == "fields = {"
        ),
        "fields dictionary",
    )

    key_matches = [
        index
        for index in range(
            fields_index,
            len(lines),
        )
        if f'"{key}"' in lines[index]
    ]

    if len(key_matches) != 1:
        raise RuntimeError(
            f"Expected one fields entry "
            f"for {key}; found "
            f"{len(key_matches)}"
        )

    start = key_matches[0]
    end = start
    balance = paren_delta(lines[start])

    while balance > 0:
        end += 1
        balance += paren_delta(lines[end])

    return "".join(
        lines[: end + 1]
        + insertion.splitlines(
            keepends=True,
        )
        + lines[end + 1 :]
    )


def patch_server(source: str) -> str:
    if "def _execute_bsr(" in source:
        print(
            "[INFO] server.py already contains BSR-v1"
        )
        return source

    if not BSR_UTILS.is_file():
        raise FileNotFoundError(
            f"Copy bsr_utils.py first: {BSR_UTILS}"
        )

    if not SERVER_METHODS_FILE.is_file():
        raise FileNotFoundError(
            f"Copy bsr_server_methods_v1.txt first: "
            f"{SERVER_METHODS_FILE}"
        )

    server_methods = SERVER_METHODS_FILE.read_text(
        encoding="utf-8",
    )

    import_anchor = (
        "from openfgl.flcore.base "
        "import BaseServer\n"
    )

    if import_anchor not in source:
        raise RuntimeError(
            "BaseServer import anchor not found"
        )

    source = source.replace(
        import_anchor,
        import_anchor + SERVER_IMPORT,
        1,
    )

    init_anchor = (
        "self.supa_blend_scope ="
        if "self.supa_blend_scope =" in source
        else "self.supa_conf_threshold ="
    )
    source = insert_after_assignment_in_method(
        source,
        class_name="FedSLAServer",
        method_name="__init__",
        needle=init_anchor,
        insertion=SERVER_INIT,
    )

    old_execute = "\n    def execute(self):\n"

    if source.count(old_execute) != 1:
        raise RuntimeError(
            "Expected exactly one execute() method"
        )

    source = source.replace(
        old_execute,
        "\n    def _execute_single(self):\n",
        1,
    )

    single_index = source.index(
        "\n    def _execute_single(self):\n"
    )
    source = (
        source[:single_index]
        + "\n"
        + server_methods
        + source[single_index:]
    )

    return source


def patch_run_exp(source: str) -> str:
    if '"--supa_route_mode"' in source:
        print(
            "[INFO] run_exp.py already contains BSR-v1"
        )
        return source

    option_anchor = (
        "--supa_blend_scope"
        if '"--supa_blend_scope"' in source
        else "--supa_conf_threshold"
    )
    source = insert_after_argparse_option(
        source,
        option_anchor,
        RUN_EXP_ARGUMENTS,
    )

    mapping_anchor = (
        "args.supa_blend_scope ="
        if "args.supa_blend_scope =" in source
        else "args.supa_conf_threshold ="
    )
    source = insert_after_assignment(
        source,
        mapping_anchor,
        RUN_EXP_MAPPING,
    )

    field_anchor = (
        "supa_blend_scope"
        if '"supa_blend_scope"' in source
        else "supa_conf_threshold"
    )
    source = insert_after_dict_entry(
        source,
        field_anchor,
        RUN_EXP_FIELDS,
    )

    return source


def validate_server(tree: ast.AST) -> None:
    functions = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }

    required = {
        "execute",
        "_execute_single",
        "_execute_bsr",
        "_is_bsr_classifier_key",
        "_compute_adaptive_beta",
    }

    missing = required - functions

    if missing:
        raise RuntimeError(
            f"Patched server missing: "
            f"{sorted(missing)}"
        )


def validate_run_exp(tree: ast.AST) -> None:
    source = ast.unparse(tree)

    for token in (
        "supa_route_mode",
        "supa_anchor_mode",
        "bsr_grid_size",
        "bsr_band_edges",
        "bsr_similarity",
        "bsr_classifier_route",
    ):
        if token not in source:
            raise RuntimeError(
                f"run_exp missing {token}"
            )


def main() -> None:
    for path in (
        SERVER,
        RUN_EXP,
        CLIENT,
        MODEL,
        TRAINER,
        BSR_UTILS,
        SERVER_METHODS_FILE,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    protected_before = {
        path: sha256(path)
        for path in (
            CLIENT,
            MODEL,
            TRAINER,
        )
    }

    server_source = SERVER.read_text(
        encoding="utf-8",
    )
    run_exp_source = RUN_EXP.read_text(
        encoding="utf-8",
    )

    parse_python(
        server_source,
        SERVER,
        "Original",
    )
    parse_python(
        run_exp_source,
        RUN_EXP,
        "Original",
    )
    parse_python(
        BSR_UTILS.read_text(encoding="utf-8"),
        BSR_UTILS,
        "BSR utils",
    )

    patched_server = patch_server(
        server_source
    )
    patched_run_exp = patch_run_exp(
        run_exp_source
    )

    server_tree = parse_python(
        patched_server,
        SERVER,
        "Patched",
    )
    run_exp_tree = parse_python(
        patched_run_exp,
        RUN_EXP,
        "Patched",
    )

    validate_server(server_tree)
    validate_run_exp(run_exp_tree)

    backup_once(SERVER)
    backup_once(RUN_EXP)

    SERVER.write_text(
        patched_server,
        encoding="utf-8",
    )
    RUN_EXP.write_text(
        patched_run_exp,
        encoding="utf-8",
    )

    for path, old_hash in protected_before.items():
        if sha256(path) != old_hash:
            raise RuntimeError(
                f"Protected file changed: {path}"
            )

        print(
            f"[PASS] unchanged: "
            f"{path.relative_to(ROOT)}"
        )

    print(
        "[PASS] BSR-v1 server patch installed"
    )
    print(
        "[PASS] default route mode=single"
    )


if __name__ == "__main__":
    main()