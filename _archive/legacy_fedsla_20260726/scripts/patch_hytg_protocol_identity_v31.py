#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import hashlib
import py_compile
import shutil
from pathlib import Path


EXPECTED_REFERENCE_CLIENT_SHA256 = (
    "2d38bfad9bb556a1d8eeaabc31da01e5ca42c550cf7aff911261d018034a219c"
)
EXPECTED_SERVER_SHA256 = (
    "6aa7fe78d8228a5376a067545f418a1b0f75faced167ec5051e180010f18e901"
)

SOURCE_PACKAGE = Path("openfgl/flcore/hytg_sp_gin")
TARGET_PACKAGE = Path("openfgl/flcore/hytg_sp_gin_protocol_v3")
BASIC_UTILS = Path("openfgl/utils/basic_utils.py")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_method(
    source: str,
    class_name: str,
    method_name: str,
) -> ast.FunctionDef:
    tree = ast.parse(source)
    for node in tree.body:
        if (
            isinstance(node, ast.ClassDef)
            and node.name == class_name
        ):
            for child in node.body:
                if (
                    isinstance(child, ast.FunctionDef)
                    and child.name == method_name
                ):
                    return child
    raise RuntimeError(
        f"Missing {class_name}.{method_name}"
    )


def insert_method_body_prefix(
    source: str,
    class_name: str,
    method_name: str,
    insertion: str,
) -> str:
    node = find_method(
        source,
        class_name,
        method_name,
    )

    line_number = node.body[0].lineno
    first = node.body[0]

    if (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        line_number = first.end_lineno + 1

    lines = source.splitlines(keepends=True)
    lines.insert(
        line_number - 1,
        insertion.rstrip() + "\n",
    )
    output = "".join(lines)
    ast.parse(output)
    return output


def insert_after_docstring(
    source: str,
    function_name: str,
    insertion: str,
) -> str:
    tree = ast.parse(source)
    function = next(
        (
            node
            for node in tree.body
            if (
                isinstance(node, ast.FunctionDef)
                and node.name == function_name
            )
        ),
        None,
    )
    if function is None:
        raise RuntimeError(
            f"Missing function {function_name}"
        )

    line_number = function.body[0].lineno
    first = function.body[0]
    if (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        line_number = first.end_lineno + 1

    lines = source.splitlines(keepends=True)
    lines.insert(
        line_number - 1,
        insertion,
    )
    output = "".join(lines)
    ast.parse(output)
    return output


PROBE_PREFIX = r'''
        control_mode = str(
            os.environ.get(
                "HYTG_PROTOCOL_V3_PROBE",
                "on",
            )
        ).strip().lower()

        if control_mode not in {
            "on",
            "zero",
        }:
            raise ValueError(
                "HYTG_PROTOCOL_V3_PROBE must "
                "be 'on' or 'zero', got "
                f"{control_mode!r}"
            )

        if control_mode == "zero":
            if self.spectral_enabled:
                raise RuntimeError(
                    "zero-probe control is valid "
                    "only when SPECTRAL_GAMMA_MAX=0"
                )

            zeros = torch.zeros(
                self.sp_k,
                dtype=torch.float32,
            )
            return ProbeResult(
                normalized_energy=zeros.clone(),
                raw_energy=zeros.clone(),
                graph_count=0,
                entropy=0.0,
            )
'''

OLD_AGGREGATION = r'''        self.global_state = (
            weighted_average_states(
                states,
                counts,
                mode=self.agg_weight,
            )
        )
'''

NEW_AGGREGATION = r'''        aggregation_control = str(
            os.environ.get(
                "HYTG_PROTOCOL_V3_AGG",
                "endpoint",
            )
        ).strip().lower()

        if aggregation_control not in {
            "endpoint",
            "delta",
        }:
            raise ValueError(
                "HYTG_PROTOCOL_V3_AGG must "
                "be 'endpoint' or 'delta', got "
                f"{aggregation_control!r}"
            )

        if aggregation_control == "endpoint":
            self.global_state = (
                weighted_average_states(
                    states,
                    counts,
                    mode=self.agg_weight,
                )
            )
        else:
            base_states = [
                messages[client_id][
                    "shared_base_state"
                ]
                for client_id in sampled
            ]

            if self.agg_weight == "sample":
                total_size = float(sum(counts))
                if total_size <= 0.0:
                    raise RuntimeError(
                        "Non-positive sample total"
                    )
                scalar_weights = [
                    float(count)
                    for count in counts
                ]
                divisor = total_size
            elif self.agg_weight in {
                "uniform",
                "equal",
            }:
                scalar_weights = [
                    1.0
                    for _ in sampled
                ]
                divisor = float(len(sampled))
            else:
                raise ValueError(
                    "Unsupported agg_weight for "
                    "delta control: "
                    f"{self.agg_weight!r}"
                )

            next_state: TensorState = {}

            for name in self.global_state:
                weighted_deltas = [
                    torch.mul(
                        (
                            state[name].detach()
                            - base_state[
                                name
                            ].detach()
                        ),
                        scalar_weight,
                    )
                    for (
                        state,
                        base_state,
                        scalar_weight,
                    ) in zip(
                        states,
                        base_states,
                        scalar_weights,
                    )
                ]

                mean_delta = torch.div(
                    torch.sum(
                        torch.stack(
                            weighted_deltas
                        ),
                        dim=0,
                    ),
                    divisor,
                ).clone()

                value = (
                    self.global_state[
                        name
                    ]
                    .detach()
                    .clone()
                )
                value.data += mean_delta
                next_state[name] = value

            self.global_state = next_state
'''

CLIENT_DISPATCH = r'''
    if args.fl_algorithm == "hytg_sp_gin_protocol_v3":
        from openfgl.flcore.hytg_sp_gin_protocol_v3.client import (
            HyTGSPGINClient,
        )
        return HyTGSPGINClient(
            args,
            client_id,
            data,
            data_dir,
            message_pool,
            device,
        )

'''

SERVER_DISPATCH = r'''
    if args.fl_algorithm == "hytg_sp_gin_protocol_v3":
        from openfgl.flcore.hytg_sp_gin_protocol_v3.server import (
            HyTGSPGINServer,
        )
        return HyTGSPGINServer(
            args,
            global_data,
            data_dir,
            message_pool,
            device,
        )

'''


def patch_client(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    source = insert_method_body_prefix(
        source,
        "HyTGSPGINClient",
        "_probe",
        PROBE_PREFIX,
    )
    path.write_text(
        source,
        encoding="utf-8",
    )


def patch_server(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    count = source.count(OLD_AGGREGATION)
    if count != 1:
        raise RuntimeError(
            "Expected exactly one current "
            "endpoint aggregation block; "
            f"found {count}"
        )
    source = source.replace(
        OLD_AGGREGATION,
        NEW_AGGREGATION,
        1,
    )
    ast.parse(source)
    path.write_text(
        source,
        encoding="utf-8",
    )


def patch_basic_utils(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    token = (
        'args.fl_algorithm == '
        '"hytg_sp_gin_protocol_v3"'
    )
    if token in source:
        print(
            "[ALREADY REGISTERED]",
            path,
        )
        return

    source = insert_after_docstring(
        source,
        "load_client",
        CLIENT_DISPATCH,
    )
    source = insert_after_docstring(
        source,
        "load_server",
        SERVER_DISPATCH,
    )
    path.write_text(
        source,
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
    )
    parser.add_argument(
        "--reference-client",
        type=Path,
        default=Path(__file__).with_name(
            "reference_hytg_client_2d38.py"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
    )
    parser.add_argument(
        "--skip-register",
        action="store_true",
    )
    args = parser.parse_args()

    repo = args.repo.resolve()
    reference_client = args.reference_client.resolve()
    source_package = repo / SOURCE_PACKAGE
    target_package = repo / TARGET_PACKAGE
    basic_utils = repo / BASIC_UTILS

    client_path = source_package / "client.py"
    server_path = source_package / "server.py"

    for path in (
        reference_client,
        client_path,
        server_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    reference_hash = sha256(reference_client)
    current_client_hash = sha256(client_path)
    server_hash = sha256(server_path)

    if reference_hash != EXPECTED_REFERENCE_CLIENT_SHA256:
        raise RuntimeError(
            "Reference HyTG client hash mismatch.\n"
            f"expected={EXPECTED_REFERENCE_CLIENT_SHA256}\n"
            f"actual={reference_hash}"
        )
    if server_hash != EXPECTED_SERVER_SHA256:
        raise RuntimeError(
            "HyTG server hash mismatch.\n"
            f"expected={EXPECTED_SERVER_SHA256}\n"
            f"actual={server_hash}"
        )

    if target_package.exists():
        if not args.force:
            raise RuntimeError(
                f"{target_package} exists. "
                "Use --force to rebuild."
            )
        backup = target_package.with_name(
            target_package.name
            + ".before_rebuild"
        )
        if backup.exists():
            shutil.rmtree(backup)
        shutil.move(
            target_package,
            backup,
        )
        print(
            "[BACKUP PACKAGE]",
            backup,
        )

    shutil.copytree(
        source_package,
        target_package,
    )
    # Keep the current worktree untouched.  Only the isolated control
    # package receives the exact client source recorded by the prior
    # alpha0 source audit.
    shutil.copy2(
        reference_client,
        target_package / "client.py",
    )

    patch_client(
        target_package / "client.py"
    )
    patch_server(
        target_package / "server.py"
    )

    init_path = target_package / "__init__.py"
    init_path.write_text(
        "from openfgl.flcore."
        "hytg_sp_gin_protocol_v3.client "
        "import HyTGSPGINClient\n"
        "from openfgl.flcore."
        "hytg_sp_gin_protocol_v3.server "
        "import HyTGSPGINServer\n\n"
        "__all__ = ["
        "'HyTGSPGINClient', "
        "'HyTGSPGINServer'"
        "]\n",
        encoding="utf-8",
    )

    compile_paths = [
        target_package / "client.py",
        target_package / "server.py",
        init_path,
    ]

    if not args.skip_register:
        if not basic_utils.is_file():
            raise FileNotFoundError(
                basic_utils
            )
        backup = basic_utils.with_name(
            basic_utils.name
            + ".before_hytg_protocol_v3"
        )
        if not backup.exists():
            shutil.copy2(
                basic_utils,
                backup,
            )
            print(
                "[BACKUP]",
                backup,
            )
        patch_basic_utils(
            basic_utils
        )
        compile_paths.append(
            basic_utils
        )

    for path in compile_paths:
        py_compile.compile(
            str(path),
            doraise=True,
        )
        print(
            "[COMPILE PASS]",
            path,
        )

    provenance = target_package / "protocol_v31_provenance.txt"
    provenance.write_text(
        "reference_client_sha256=" + reference_hash + "\n"
        "current_client_left_unchanged_sha256=" + current_client_hash + "\n"
        "server_sha256=" + server_hash + "\n",
        encoding="utf-8",
    )

    print(
        "[REFERENCE CLIENT SHA256]",
        reference_hash,
    )
    print(
        "[CURRENT CLIENT LEFT UNCHANGED]",
        current_client_hash,
    )
    print(
        "[SERVER SHA256]",
        server_hash,
    )
    print(
        "[OK] Registered "
        "--algorithm "
        "hytg_sp_gin_protocol_v3"
    )


if __name__ == "__main__":
    main()
