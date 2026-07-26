#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import py_compile
import subprocess
import sys
from pathlib import Path


MODEL_SOURCE = 'from __future__ import annotations\n\nimport torch\nimport torch.nn.functional as F\nfrom torch import nn\nfrom torch_geometric.nn import GINConv, global_add_pool\n\n\nclass ProbeGIN(nn.Module):\n    """GIN backbone aligned with OpenFGL GCFL+ and exposing node features.\n\n    The attributes ``nn1`` and ``nnk`` intentionally mirror the original\n    GCFL+ implementation. The same MLP modules are also registered inside\n    ``graph_convs`` through ``GINConv``. This preserves the original\n    ``state_dict`` keys while adding only ``encode_nodes``; no trainable\n    spectral-probe parameters are introduced.\n    """\n\n    def __init__(\n        self,\n        input_dim: int,\n        hid_dim: int,\n        output_dim: int,\n        num_layers: int = 2,\n        dropout: float = 0.5,\n    ) -> None:\n        super().__init__()\n\n        if input_dim <= 0:\n            raise ValueError("input_dim must be positive")\n        if hid_dim <= 0:\n            raise ValueError("hid_dim must be positive")\n        if output_dim <= 0:\n            raise ValueError("output_dim must be positive")\n        if num_layers <= 0:\n            raise ValueError("num_layers must be positive")\n        if not 0.0 <= dropout < 1.0:\n            raise ValueError("dropout must be in [0, 1)")\n\n        self.num_layers = int(num_layers)\n        self.dropout = float(dropout)\n\n        self.pre = nn.Sequential(\n            nn.Linear(input_dim, hid_dim)\n        )\n\n        self.graph_convs = nn.ModuleList()\n\n        self.nn1 = nn.Sequential(\n            nn.Linear(hid_dim, hid_dim),\n            nn.ReLU(),\n            nn.Linear(hid_dim, hid_dim),\n        )\n        self.graph_convs.append(\n            GINConv(self.nn1)\n        )\n\n        for _ in range(self.num_layers - 1):\n            self.nnk = nn.Sequential(\n                nn.Linear(hid_dim, hid_dim),\n                nn.ReLU(),\n                nn.Linear(hid_dim, hid_dim),\n            )\n            self.graph_convs.append(\n                GINConv(self.nnk)\n            )\n\n        self.post = nn.Sequential(\n            nn.Linear(hid_dim, hid_dim),\n            nn.ReLU(),\n        )\n        self.readout = nn.Sequential(\n            nn.Linear(hid_dim, output_dim)\n        )\n\n    def encode_nodes(\n        self,\n        data,\n    ) -> torch.Tensor:\n        x = self.pre(data.x)\n\n        for layer_id in range(len(self.graph_convs)):\n            x = self.graph_convs[layer_id](\n                x,\n                data.edge_index,\n            )\n            x = F.relu(x)\n            x = F.dropout(\n                x,\n                p=self.dropout,\n                training=self.training,\n            )\n\n        return x\n\n    def forward(\n        self,\n        data,\n    ):\n        node_embedding = self.encode_nodes(data)\n\n        graph_embedding = global_add_pool(\n            node_embedding,\n            data.batch,\n        )\n\n        logits = self.post(graph_embedding)\n        logits = F.dropout(\n            logits,\n            p=self.dropout,\n            training=self.training,\n        )\n        logits = self.readout(logits)\n\n        return graph_embedding, logits\n'

PATH_BLOCK = 'from pathlib import Path\nimport sys\n\nREPO_ROOT = Path(__file__).resolve().parents[1]\nif str(REPO_ROOT) not in sys.path:\n    sys.path.insert(0, str(REPO_ROOT))\n\n'


def backup_once(path: Path, suffix: str) -> None:
    backup = path.with_name(path.name + suffix)

    if backup.exists():
        print(f"[BACKUP EXISTS] {backup}")
        return

    backup.write_bytes(path.read_bytes())
    print(f"[BACKUP] {backup}")


def patch_test_import_path(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    marker = "REPO_ROOT = Path(__file__).resolve().parents[1]"

    if marker in text:
        print(f"[PATH ALREADY FIXED] {path}")
        return

    future_line = "from __future__ import annotations\n\n"

    if future_line in text:
        text = text.replace(
            future_line,
            future_line + PATH_BLOCK,
            1,
        )
    else:
        text = PATH_BLOCK + text

    path.write_text(text, encoding="utf-8")
    print(f"[PATH FIXED] {path}")


def verify_local_import(repo: Path) -> None:
    command = [
        sys.executable,
        "-c",
        (
            "import openfgl; "
            "import openfgl.flcore.hytg_sp_gin as m; "
            "print('openfgl:', openfgl.__file__); "
            "print('hytg_sp_gin:', m.__file__)"
        ),
    ]

    env = dict(os.environ)
    env["PYTHONPATH"] = (
        str(repo)
        + ":"
        + env.get("PYTHONPATH", "")
    )

    completed = subprocess.run(
        command,
        cwd=repo,
        check=True,
        text=True,
        capture_output=True,
        env=env,
    )

    print(completed.stdout.strip())


def run_test(repo: Path, relative_path: str) -> None:
    print(f"[RUN TEST] {relative_path}")

    completed = subprocess.run(
        [sys.executable, relative_path],
        cwd=repo,
        text=True,
    )

    if completed.returncode != 0:
        raise RuntimeError(
            f"Test failed: {relative_path}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Apply the HyTG-SP-GIN v1.1 model-key and "
            "test-import fixes directly inside a local WSL repository."
        )
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help=(
            "OpenFGL repository root. By default, use the parent "
            "directory of this scripts directory."
        ),
    )
    parser.add_argument(
        "--run-tests",
        action="store_true",
        help="Run both HyTG-SP-GIN tests after patching.",
    )
    args = parser.parse_args()

    repo = args.repo.expanduser().resolve()

    model_path = (
        repo
        / "openfgl/flcore/hytg_sp_gin/model.py"
    )
    utility_test = (
        repo
        / "tests/test_hytg_sp_gin_utils.py"
    )
    backbone_test = (
        repo
        / "tests/test_hytg_sp_gin_backbone.py"
    )
    gcfl_model = (
        repo
        / "openfgl/flcore/gcfl_plus/models.py"
    )

    required = [
        model_path,
        utility_test,
        backbone_test,
        gcfl_model,
    ]

    missing = [
        path
        for path in required
        if not path.is_file()
    ]
    if missing:
        print("[FATAL] Missing required files:", file=sys.stderr)
        for path in missing:
            print(f"  {path}", file=sys.stderr)
        return 2

    print(f"[REPO] {repo}")

    backup_once(
        model_path,
        ".before_hytg_sp_gin_v11_local",
    )
    model_path.write_text(
        MODEL_SOURCE,
        encoding="utf-8",
    )
    print(f"[REPLACED] {model_path}")

    for test_path in [
        utility_test,
        backbone_test,
    ]:
        backup_once(
            test_path,
            ".before_hytg_sp_gin_v11_local",
        )
        patch_test_import_path(test_path)

    for path in [
        model_path,
        utility_test,
        backbone_test,
    ]:
        py_compile.compile(
            str(path),
            doraise=True,
        )
        print(f"[COMPILE PASS] {path}")

    verify_local_import(repo)

    if args.run_tests:
        run_test(
            repo,
            "tests/test_hytg_sp_gin_utils.py",
        )
        run_test(
            repo,
            "tests/test_hytg_sp_gin_backbone.py",
        )

    print(
        "[OK] HyTG-SP-GIN v1.1 local WSL fix applied."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())