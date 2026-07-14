#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import py_compile
import shutil
from pathlib import Path


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"{label}: expected exactly one match, found {count}"
        )
    return text.replace(old, new, 1)


def backup_once(path: Path, suffix: str) -> None:
    backup = path.with_name(path.name + suffix)
    if not backup.exists():
        shutil.copy2(path, backup)
        print(f"[BACKUP] {backup}")


def patch_client(text: str) -> str:
    if "warmup_total_epochs = (" not in text:
        anchor = '''    def execute(self):
'''
        method = '''    def _execute_safe_adapter(self):
        """Preserve the local epoch budget during Adapter warmup.

        The parent FedSLA implementation skips the Adapter phase during
        warmup. HyTG-Full uses global_epochs=4 and adapter_epochs=1, so
        skipping that phase would train only four epochs while the
        cluster-only control trains five. During warmup, spend the full
        4+1 budget on the shared cluster backbone with Adapter scale 0.
        """
        current_round = int(
            self.message_pool.get("round", 0)
        )

        if current_round < self.adapter_warmup_rounds:
            train_loader = self.task.processed_data[
                "train_dataloader"
            ]
            warmup_total_epochs = (
                self.global_epochs + self.adapter_epochs
            )
            if warmup_total_epochs > 0:
                self._train_epochs(
                    train_loader=train_loader,
                    epochs=warmup_total_epochs,
                    train_local=False,
                    adapter_scale=0.0,
                    include_adapter_reg=False,
                )

            self.selected_adapter_score = None
            self._set_adapter_scale(0.0)
            return

        super()._execute_safe_adapter()

'''
        text = replace_once(
            text,
            anchor,
            method + anchor,
            "HyTG safe-adapter override insertion",
        )

    if '"hytg_effective_adapter_scale"' not in text:
        old = '''        signature = self._hytg_signature.detach().float().cpu()
        message.update(
            {
                "hytg_signature": signature,
'''
        new = '''        signature = self._hytg_signature.detach().float().cpu()
        current_round = int(
            self.message_pool.get("round", 0)
        )
        raw_adapter_scale = float(
            message.get("adapter_gate", 0.0)
        )
        effective_adapter_scale = (
            0.0
            if self.hytg_mode == "cluster_only"
            else raw_adapter_scale
        )
        adapter_eligible = float(
            self.hytg_mode == "cluster_adapter"
            and current_round >= self.adapter_warmup_rounds
        )

        message.update(
            {
                "hytg_signature": signature,
'''
        text = replace_once(
            text,
            old,
            new,
            "HyTG client diagnostic preamble",
        )

        old = '''                "hytg_update_norm": float(
                    self._hytg_update_norm
                ),
                "hytg_mode": self.hytg_mode,
'''
        new = '''                "hytg_update_norm": float(
                    self._hytg_update_norm
                ),
                "hytg_mode": self.hytg_mode,
                "hytg_raw_adapter_scale": (
                    raw_adapter_scale
                ),
                "hytg_effective_adapter_scale": (
                    effective_adapter_scale
                ),
                "hytg_adapter_eligible": (
                    adapter_eligible
                ),
'''
        text = replace_once(
            text,
            old,
            new,
            "HyTG client diagnostic fields",
        )

    ast.parse(text)
    return text


def patch_server(text: str) -> str:
    if '"hytg_adapter_eligible_ratio": 0.0' not in text:
        old = '''            "hytg_adapter_active_ratio": 0.0,
            "hytg_signature_dim": 0.0,
'''
        new = '''            "hytg_adapter_active_ratio": 0.0,
            "hytg_adapter_eligible_ratio": 0.0,
            "hytg_signature_dim": 0.0,
'''
        text = replace_once(
            text,
            old,
            new,
            "HyTG empty-summary eligible ratio",
        )

    if 'hytg_effective_adapter_scale' not in text:
        old = '''        adapter_scales = [
            float(
                messages[client_id].get(
                    "adapter_gate",
                    0.0,
                )
            )
            for client_id in sampled
        ]
'''
        new = '''        adapter_scales = [
            float(
                messages[client_id].get(
                    "hytg_effective_adapter_scale",
                    0.0
                    if messages[client_id].get(
                        "hytg_mode"
                    ) == "cluster_only"
                    else messages[client_id].get(
                        "adapter_gate",
                        0.0,
                    ),
                )
            )
            for client_id in sampled
        ]
        adapter_eligible = [
            float(
                messages[client_id].get(
                    "hytg_adapter_eligible",
                    0.0,
                )
            )
            for client_id in sampled
        ]
'''
        text = replace_once(
            text,
            old,
            new,
            "HyTG effective adapter scale summary",
        )

        old = '''            "hytg_adapter_active_ratio": float(
                np.mean(
                    [
                        value > 1e-12
                        for value in adapter_scales
                    ]
                )
            ),
            "hytg_signature_dim": float(
'''
        new = '''            "hytg_adapter_active_ratio": float(
                np.mean(
                    [
                        value > 1e-12
                        for value in adapter_scales
                    ]
                )
            ),
            "hytg_adapter_eligible_ratio": float(
                np.mean(adapter_eligible)
            ),
            "hytg_signature_dim": float(
'''
        text = replace_once(
            text,
            old,
            new,
            "HyTG eligible-ratio summary field",
        )

    ast.parse(text)
    return text


def patch_cluster_analyzer(text: str) -> str:
    if '"adapter_eligible_ratio"' not in text:
        old = '''                "adapter_active_ratio": float(
                    summary.get(
                        "hytg_adapter_active_ratio",
                        0.0,
                    )
                ),
                "signature_dim": int(
'''
        new = '''                "adapter_active_ratio": float(
                    summary.get(
                        "hytg_adapter_active_ratio",
                        0.0,
                    )
                ),
                "adapter_eligible_ratio": float(
                    summary.get(
                        "hytg_adapter_eligible_ratio",
                        0.0,
                    )
                ),
                "signature_dim": int(
'''
        text = replace_once(
            text,
            old,
            new,
            "cluster analyzer eligible column",
        )

        old = '''        "last10_adapter_active_ratio": float(
            last_window[
                "adapter_active_ratio"
            ].mean()
        ),
    }
'''
        new = '''        "last10_adapter_active_ratio": float(
            last_window[
                "adapter_active_ratio"
            ].mean()
        ),
        "last10_adapter_eligible_ratio": float(
            last_window[
                "adapter_eligible_ratio"
            ].mean()
        ),
    }
'''
        text = replace_once(
            text,
            old,
            new,
            "cluster analyzer eligible report",
        )

        old = '''    print(
        "Last-10 adapter active ratio: "
        f"{report['last10_adapter_active_ratio']:.6f}"
    )
'''
        new = '''    print(
        "Last-10 adapter eligible ratio: "
        f"{report['last10_adapter_eligible_ratio']:.6f}"
    )
    print(
        "Last-10 adapter active ratio  : "
        f"{report['last10_adapter_active_ratio']:.6f}"
    )
'''
        text = replace_once(
            text,
            old,
            new,
            "cluster analyzer eligible print",
        )

    ast.parse(text)
    return text


def patch_performance_analyzer(text: str) -> str:
    if '"num_rounds": float(len(curve))' not in text:
        old = '''        "method": name,
        "result_dir": str(result_dir),
        "selected_round": float(
'''
        new = '''        "method": name,
        "result_dir": str(result_dir),
        "num_rounds": float(len(curve)),
        "selected_round": float(
'''
        text = replace_once(
            text,
            old,
            new,
            "performance analyzer round count",
        )

    if 'SMOKE_ONLY_NO_ALGORITHM_DECISION' not in text:
        old = '''    if (
        delta["full_minus_gcfl_val_f1"] >= 0.005
'''
        new = '''    minimum_rounds = min(
        int(results[name]["num_rounds"])
        for name in [
            "gcfl_plus",
            "hytg_cluster",
            "hytg_full",
        ]
    )
    if minimum_rounds < 10:
        return (
            "SMOKE_ONLY_NO_ALGORITHM_DECISION",
            delta,
        )

    if (
        delta["full_minus_gcfl_val_f1"] >= 0.005
'''
        text = replace_once(
            text,
            old,
            new,
            "performance analyzer smoke guard",
        )

    ast.parse(text)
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
        "client": repo / "openfgl/flcore/fedsla_hytg/client.py",
        "server": repo / "openfgl/flcore/fedsla_hytg/server.py",
        "cluster_analyzer": repo / "scripts/analyze_hytg_clusters.py",
        "performance_analyzer": repo / "scripts/analyze_fedsla_hytg_v1.py",
    }
    for path in paths.values():
        if not path.is_file():
            raise SystemExit(f"Missing required file: {path}")

    original = {
        name: path.read_text(encoding="utf-8")
        for name, path in paths.items()
    }
    patched = {
        "client": patch_client(original["client"]),
        "server": patch_server(original["server"]),
        "cluster_analyzer": patch_cluster_analyzer(
            original["cluster_analyzer"]
        ),
        "performance_analyzer": patch_performance_analyzer(
            original["performance_analyzer"]
        ),
    }

    # Validate all outputs before writing any of them.
    for name, text in patched.items():
        compile(text, str(paths[name]), "exec")

    for path in paths.values():
        backup_once(path, ".before_hytg_v14")

    for name, path in paths.items():
        path.write_text(patched[name], encoding="utf-8")
        py_compile.compile(str(path), doraise=True)
        print(f"[PATCHED] {path}")

    print(
        "[OK] HyTG v1.4 budget-preserving warmup and "
        "effective-adapter diagnostics applied."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())