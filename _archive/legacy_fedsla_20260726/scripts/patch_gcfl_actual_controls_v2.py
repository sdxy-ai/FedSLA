#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import hashlib
import py_compile
import shutil
from pathlib import Path

EXPECTED_CLIENT_SHA256 = "7a786495e30470168319478a355463d893595b047ac41f19a3b67d06132fd077"
EXPECTED_SERVER_SHA256 = "ba6704b8d970db8f6ac58b4d711c2049c4ee96a167cd5b6e05f17436e05ce9fe"
SOURCE_PACKAGE = Path("openfgl/flcore/gcfl_plus")
TARGET_PACKAGE = Path("openfgl/flcore/gcfl_plus_control_v2")
BASIC_UTILS = Path("openfgl/utils/basic_utils.py")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse(source: str, filename: str = "<source>") -> ast.Module:
    return ast.parse(source, filename=filename)


def find_class(source: str, base_token: str) -> ast.ClassDef:
    tree = parse(source)
    matches = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        bases = [ast.unparse(base) for base in node.bases]
        if any(base_token in base for base in bases):
            matches.append(node)
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one class inheriting {base_token}, "
            f"found {[node.name for node in matches]}"
        )
    return matches[0]


def find_method(source: str, class_name: str, method_name: str) -> ast.FunctionDef:
    tree = parse(source)
    class_node = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == class_name
        ),
        None,
    )
    if class_node is None:
        raise RuntimeError(f"Class not found: {class_name}")
    method = next(
        (
            node
            for node in class_node.body
            if isinstance(node, ast.FunctionDef) and node.name == method_name
        ),
        None,
    )
    if method is None:
        raise RuntimeError(f"Method not found: {class_name}.{method_name}")
    return method


def replace_method(
    source: str,
    class_name: str,
    method_name: str,
    replacement: str,
) -> str:
    node = find_method(source, class_name, method_name)
    lines = source.splitlines(keepends=True)
    lines[node.lineno - 1 : node.end_lineno] = [replacement.rstrip() + "\n"]
    output = "".join(lines)
    parse(output)
    return output


def insert_after_future_import(source: str, insertion: str) -> str:
    if insertion.strip() in source:
        return source
    lines = source.splitlines(keepends=True)
    position = 0
    for index, line in enumerate(lines):
        if line.startswith("from __future__ import"):
            position = index + 1
    lines.insert(position, insertion)
    output = "".join(lines)
    parse(output)
    return output


def insert_after_docstring(
    source: str,
    function_name: str,
    insertion: str,
) -> str:
    tree = parse(source)
    function = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == function_name
        ),
        None,
    )
    if function is None:
        raise RuntimeError(f"Top-level function not found: {function_name}")
    line_number = function.body[0].lineno
    first = function.body[0]
    if (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        line_number = first.end_lineno + 1
    lines = source.splitlines(keepends=True)
    lines.insert(line_number - 1, insertion)
    output = "".join(lines)
    parse(output)
    return output


CLIENT_EXECUTE = r'''
    def execute(self):
        """Run one local GCFL+ factor-control step."""
        mode = str(
            os.environ.get("GCFL_CONTROL_V2_MODE", "original")
        ).strip().lower()
        allowed = {
            "original",
            "no_rollback",
            "reset_shared_optim",
            "reset_all_optim",
            "no_rollback_reset_shared_optim",
        }
        if mode not in allowed:
            raise ValueError(
                "GCFL_CONTROL_V2_MODE must be one of "
                f"{sorted(allowed)}, got {mode!r}"
            )

        if self.message_pool["round"] == 0:
            self.gconvNames = tuple(
                self.message_pool["server"]["cluster_weights"][0][0].keys()
            )

        for i, ids in enumerate(self.message_pool["server"]["cluster_indices"]):
            if self.client_id in ids:
                j = ids.index(self.client_id)
                tar = self.message_pool["server"]["cluster_weights"][i][j]
                for key in tar:
                    self.W[key].data.copy_(tar[key].data)
                break
        else:
            raise RuntimeError(
                f"Client {self.client_id} is absent from all server clusters"
            )

        shared_names = tuple(self.gconvNames)
        shared_parameters = [self.W[name] for name in shared_names]
        private_names = [name for name in self.W if name not in shared_names]
        optimizer = self.task.optim

        state_entries_before = len(optimizer.state)
        shared_state_entries_before = sum(
            int(parameter in optimizer.state) for parameter in shared_parameters
        )

        if mode in {
            "reset_shared_optim",
            "no_rollback_reset_shared_optim",
        }:
            for parameter in shared_parameters:
                optimizer.state.pop(parameter, None)
        elif mode == "reset_all_optim":
            optimizer.state.clear()

        state_entries_after_reset = len(optimizer.state)
        shared_state_entries_after_reset = sum(
            int(parameter in optimizer.state) for parameter in shared_parameters
        )

        for key in shared_names:
            self.W_old[key].data.copy_(self.W[key].data)

        private_before = {
            name: self.W[name].detach().clone() for name in private_names
        }

        self.task.train()

        for key in shared_names:
            self.dW[key].data.copy_(self.W[key].data - self.W_old[key].data)

        grads_conv = {
            key: self.W[key].grad.detach()
            for key in shared_names
            if self.W[key].grad is not None
        }
        if not grads_conv:
            raise RuntimeError(
                f"GCFL+ control client {self.client_id} did not obtain "
                "graph-convolution gradients"
            )

        self.convGradsNorm = torch.norm(flatten(grads_conv)).item()
        if not np.isfinite(self.convGradsNorm):
            raise FloatingPointError(
                f"Non-finite gradient norm: {self.convGradsNorm}"
            )

        shared_sq = sum(
            torch.sum(self.dW[key].detach().float().pow(2))
            for key in shared_names
        )
        shared_update_norm = float(torch.sqrt(shared_sq).item())

        if private_names:
            private_sq = sum(
                torch.sum(
                    (self.W[name].detach() - private_before[name])
                    .float()
                    .pow(2)
                )
                for name in private_names
            )
            private_update_norm = float(torch.sqrt(private_sq).item())
        else:
            private_update_norm = 0.0

        rollback_enabled = mode not in {
            "no_rollback",
            "no_rollback_reset_shared_optim",
        }
        if rollback_enabled:
            for key in shared_names:
                self.W[key].data.copy_(self.W_old[key].data)

        self._control_v2_audit = {
            "round": int(self.message_pool["round"]),
            "client_id": int(self.client_id),
            "mode": mode,
            "rollback_enabled": int(rollback_enabled),
            "optimizer_class": (
                optimizer.__class__.__module__
                + "."
                + optimizer.__class__.__name__
            ),
            "optimizer_state_entries_before": int(state_entries_before),
            "optimizer_shared_state_entries_before": int(
                shared_state_entries_before
            ),
            "optimizer_state_entries_after_reset": int(
                state_entries_after_reset
            ),
            "optimizer_shared_state_entries_after_reset": int(
                shared_state_entries_after_reset
            ),
            "optimizer_state_entries_after_train": int(len(optimizer.state)),
            "optimizer_shared_state_entries_after_train": int(
                sum(parameter in optimizer.state for parameter in shared_parameters)
            ),
            "shared_parameter_count": int(
                sum(parameter.numel() for parameter in shared_parameters)
            ),
            "private_parameter_count": int(
                sum(self.W[name].numel() for name in private_names)
            ),
            "shared_update_norm": shared_update_norm,
            "private_update_norm": private_update_norm,
            "conv_grad_norm": float(self.convGradsNorm),
        }
'''


CLIENT_SEND = r'''
    def send_message(self):
        if self.gconvNames is None:
            raise RuntimeError(
                f"GCFL+ control client {self.client_id}: shared names "
                "are not initialized"
            )

        shared_names = list(self.gconvNames)
        shared_W = {
            name: self.W[name].detach().clone() for name in shared_names
        }
        shared_dW = {
            name: self.dW[name].detach().clone() for name in shared_names
        }
        shared_weight_numel = sum(
            int(value.numel()) for value in shared_W.values()
        )
        shared_update_numel = sum(
            int(value.numel()) for value in shared_dW.values()
        )

        message = {
            "num_samples": self.task.num_samples,
            "W": shared_W,
            "dW": shared_dW,
            "convGradsNorm": float(self.convGradsNorm),
            "num_upload_params": int(
                shared_weight_numel + shared_update_numel + 1
            ),
            "control_v2_audit": dict(
                getattr(self, "_control_v2_audit", {})
            ),
        }
        self.message_pool[f"client_{self.client_id}"] = message

        audit = message["control_v2_audit"]
        if audit:
            exp_name = str(self.args.exp_name)
            seed = getattr(self.args, "seed", None)
            if seed is not None:
                suffix = f"_seed_{seed}"
                if not exp_name.endswith(suffix):
                    exp_name += suffix
            result_dir = Path(self.args.result_root) / exp_name
            result_dir.mkdir(parents=True, exist_ok=True)
            audit_path = result_dir / "gcfl_control_v2_audit.jsonl"
            with audit_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        audit,
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )
'''


CLIENT_DISPATCH = r'''
    if args.fl_algorithm == "gcfl_plus_control_v2":
        from openfgl.flcore.gcfl_plus_control_v2.client import (
            GCFLPlusClient,
        )
        return GCFLPlusClient(
            args,
            client_id,
            data,
            data_dir,
            message_pool,
            device,
        )

'''

SERVER_DISPATCH = r'''
    if args.fl_algorithm == "gcfl_plus_control_v2":
        from openfgl.flcore.gcfl_plus_control_v2.server import (
            GCFLPlusServer,
        )
        return GCFLPlusServer(
            args,
            global_data,
            data_dir,
            message_pool,
            device,
        )

'''


def patch_client(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    source = insert_after_future_import(
        source,
        "import json\nimport os\nfrom pathlib import Path\n",
    )
    class_node = find_class(source, "BaseClient")
    source = replace_method(
        source,
        class_node.name,
        "execute",
        CLIENT_EXECUTE,
    )
    source = replace_method(
        source,
        class_node.name,
        "send_message",
        CLIENT_SEND,
    )
    path.write_text(source, encoding="utf-8")


def patch_basic_utils(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    token = 'args.fl_algorithm == "gcfl_plus_control_v2"'
    if token not in source:
        source = insert_after_docstring(source, "load_client", CLIENT_DISPATCH)
        source = insert_after_docstring(source, "load_server", SERVER_DISPATCH)
    path.write_text(source, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--allow-source-hash-mismatch", action="store_true")
    args = parser.parse_args()
    repo = args.repo.resolve()

    source_package = repo / SOURCE_PACKAGE
    target_package = repo / TARGET_PACKAGE
    basic_utils = repo / BASIC_UTILS
    client_path = source_package / "client.py"
    server_path = source_package / "server.py"

    for path in (client_path, server_path, basic_utils):
        if not path.is_file():
            raise FileNotFoundError(path)

    client_hash = sha256(client_path)
    server_hash = sha256(server_path)
    if not args.allow_source_hash_mismatch and (
        client_hash != EXPECTED_CLIENT_SHA256
        or server_hash != EXPECTED_SERVER_SHA256
    ):
        raise RuntimeError(
            "GCFL+ source hashes do not match the pairv2-audited version.\n"
            f"client={client_hash}\nserver={server_hash}"
        )

    if target_package.exists():
        if not args.force:
            raise RuntimeError(
                f"{target_package} exists. Use --force to rebuild."
            )
        backup = target_package.with_name(
            target_package.name + ".before_rebuild"
        )
        if backup.exists():
            shutil.rmtree(backup)
        shutil.move(target_package, backup)
        print("[BACKUP PACKAGE]", backup)

    shutil.copytree(source_package, target_package)
    patch_client(target_package / "client.py")

    init_path = target_package / "__init__.py"
    init_path.write_text(
        "from openfgl.flcore.gcfl_plus_control_v2.client "
        "import GCFLPlusClient\n"
        "from openfgl.flcore.gcfl_plus_control_v2.server "
        "import GCFLPlusServer\n\n"
        "__all__ = ['GCFLPlusClient', 'GCFLPlusServer']\n",
        encoding="utf-8",
    )

    backup_basic = basic_utils.with_name(
        basic_utils.name + ".before_gcfl_control_v2"
    )
    if not backup_basic.exists():
        shutil.copy2(basic_utils, backup_basic)
        print("[BACKUP]", backup_basic)
    patch_basic_utils(basic_utils)

    for path in (
        target_package / "client.py",
        target_package / "server.py",
        init_path,
        basic_utils,
    ):
        py_compile.compile(str(path), doraise=True)
        print("[COMPILE PASS]", path)

    print("[SOURCE CLIENT SHA256]", client_hash)
    print("[SOURCE SERVER SHA256]", server_hash)
    print("[OK] Registered --algorithm gcfl_plus_control_v2")


if __name__ == "__main__":
    main()
