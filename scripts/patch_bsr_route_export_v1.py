#!/usr/bin/env python3
from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SERVER = ROOT / "openfgl/flcore/fedsla/server.py"

CALL_MARKER = "                reconstruction_errors = []\n"

CALL_BLOCK = """                self._save_bsr_route_snapshot(
                    active_client_ids=active_client_ids,
                    routes=routes,
                    band_betas=band_betas,
                    band_entropy=band_entropy,
                    normalized_energy=normalized_energy,
                    direction_similarity=direction_similarity,
                    classifier_routes=classifier_routes,
                    classifier_betas=classifier_betas,
                    base_weights=base_weights,
                    exact_count=exact_count,
                )

"""

METHOD_MARKER = "    def _execute_single(self):\n"

HELPER_METHOD = r"""    def _save_bsr_route_snapshot(
        self,
        *,
        active_client_ids,
        routes,
        band_betas,
        band_entropy,
        normalized_energy,
        direction_similarity,
        classifier_routes,
        classifier_betas,
        base_weights,
        exact_count,
    ):
        # Save BSR routing tensors without changing training.
        import os
        from pathlib import Path

        import numpy as np

        enabled = os.environ.get(
            "BSR_SAVE_ROUTES",
            "0",
        ).strip().lower()

        if enabled not in {
            "1",
            "true",
            "yes",
            "on",
        }:
            return

        round_id = int(
            getattr(self, "round", -1)
        )

        every_text = os.environ.get(
            "BSR_SAVE_ROUTE_EVERY",
            "1",
        )
        try:
            every = max(
                1,
                int(every_text),
            )
        except ValueError:
            every = 1

        selected_text = os.environ.get(
            "BSR_SAVE_ROUTE_ROUNDS",
            "",
        ).strip()

        if selected_text:
            selected_rounds = {
                int(item)
                for item in selected_text.replace(
                    ",",
                    " ",
                ).split()
                if item
            }
            if round_id not in selected_rounds:
                return
        elif round_id % every != 0:
            return

        args = getattr(
            self,
            "args",
            None,
        )
        result_root = getattr(
            args,
            "result_root",
            "./results",
        )
        exp_name = getattr(
            args,
            "exp",
            None,
        )

        if not exp_name:
            return

        route_dir = (
            Path(result_root)
            / str(exp_name)
            / "bsr_routes"
        )
        route_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        destination = (
            route_dir
            / f"round_{round_id:04d}.npz"
        )
        temporary = destination.with_suffix(
            ".npz.tmp"
        )

        def as_numpy(value):
            if hasattr(value, "detach"):
                value = (
                    value.detach()
                    .float()
                    .cpu()
                    .numpy()
                )
            return np.asarray(value)

        num_clients = len(
            active_client_ids
        )
        exact_rate = (
            float(exact_count)
            / float(max(num_clients, 1))
        )

        payload = {
            "round": np.asarray(
                round_id,
                dtype=np.int64,
            ),
            "client_ids": np.asarray(
                active_client_ids,
                dtype=np.int64,
            ),
            "routes": as_numpy(routes),
            "band_betas": as_numpy(
                band_betas
            ),
            "band_entropy": as_numpy(
                band_entropy
            ),
            "normalized_energy": as_numpy(
                normalized_energy
            ),
            "direction_similarity": as_numpy(
                direction_similarity
            ),
            "classifier_routes": as_numpy(
                classifier_routes
            ),
            "classifier_betas": as_numpy(
                classifier_betas
            ),
            "base_weights": as_numpy(
                base_weights
            ),
            "band_edges": np.asarray(
                self.bsr_band_edges,
                dtype=np.float64,
            ),
            "anchor_exact_rate": np.asarray(
                exact_rate,
                dtype=np.float64,
            ),
            "anchor_mode": np.asarray(
                str(self.supa_anchor_mode)
            ),
            "similarity": np.asarray(
                str(self.bsr_similarity)
            ),
            "classifier_route_mode": np.asarray(
                str(
                    self.bsr_classifier_route
                )
            ),
            "band_gate": np.asarray(
                int(bool(self.bsr_band_gate)),
                dtype=np.int64,
            ),
        }

        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                **payload,
            )

        os.replace(
            temporary,
            destination,
        )

"""


def patch_server(source: str) -> str:
    if "def _save_bsr_route_snapshot(" not in source:
        if METHOD_MARKER not in source:
            raise RuntimeError(
                "Could not find _execute_single marker."
            )
        source = source.replace(
            METHOD_MARKER,
            HELPER_METHOD + METHOD_MARKER,
            1,
        )

    if "self._save_bsr_route_snapshot(" not in source:
        if CALL_MARKER not in source:
            raise RuntimeError(
                "Could not find reconstruction_errors marker."
            )
        source = source.replace(
            CALL_MARKER,
            CALL_BLOCK + CALL_MARKER,
            1,
        )

    ast.parse(source)
    return source


def main() -> None:
    if not SERVER.is_file():
        raise FileNotFoundError(SERVER)

    original = SERVER.read_text(
        encoding="utf-8"
    )
    patched = patch_server(original)

    if patched == original:
        print("[KEEP] route exporter already installed")
        return

    backup = SERVER.with_name(
        SERVER.name + ".before_route_export_v1"
    )
    if not backup.exists():
        backup.write_text(
            original,
            encoding="utf-8",
        )
        print(
            "[BACKUP]",
            backup.relative_to(ROOT),
        )

    SERVER.write_text(
        patched,
        encoding="utf-8",
    )

    compile(
        patched,
        str(SERVER),
        "exec",
    )

    print(
        "[PASS] patched",
        SERVER.relative_to(ROOT),
    )
    print(
        "[PASS] BSR route snapshot exporter installed"
    )


if __name__ == "__main__":
    main()