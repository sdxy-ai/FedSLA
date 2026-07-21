from __future__ import annotations

import os

from openfgl.flcore.hytg_sp_gin.client import (
    HyTGSPGINClient,
)

from .corruption import (
    resolve_client_config,
    transform_dataset,
)
from .utils import (
    append_manifest_row,
    result_dir_from_args,
)


class HyTGSPGINSRAClient(HyTGSPGINClient):
    """Structure-recovery audit client.

    The parent model/training protocol is unchanged. This subclass replaces the
    local graph topology with a deterministic corrupted/restored view before
    the first communication round. The same deleted-edge set is reused for all
    restore fractions, enabling paired recovery-budget comparisons.
    """

    def __init__(
        self,
        args,
        client_id,
        data,
        data_dir,
        message_pool,
        device,
    ):
        super().__init__(
            args,
            client_id,
            data,
            data_dir,
            message_pool,
            device,
        )

        self.sra_config = resolve_client_config(
            args,
            int(client_id),
        )
        transformed, stats = transform_dataset(
            dataset=self.task.data,
            config=self.sra_config,
            client_id=int(client_id),
        )
        self.sra_stats = dict(stats)

        self.task.data = transformed
        self.task.rebuild_loaders_from_current_data(
            rerun_processing=False,
        )

        # The parent lazily builds deterministic probe/calibration loaders.
        # Clear all references after replacing the graph topology.
        for name in (
            "_probe_loader_cache",
            "_spectral_train_loader_cache",
            "_spectral_val_loader_cache",
            "_spectral_calibration_loader_cache",
        ):
            setattr(self, name, None)

        datasets = getattr(args, "dataset", [])
        if isinstance(datasets, (list, tuple)):
            dataset_name = (
                str(datasets[int(client_id)])
                if int(client_id) < len(datasets)
                else str(client_id)
            )
        else:
            dataset_name = str(datasets)

        self.sra_manifest_row = {
            "scenario_tag": os.environ.get(
                "SRA_SCENARIO_TAG",
                "unknown",
            ),
            "dataset": dataset_name,
            "client_id": int(client_id),
            "seed": int(getattr(args, "seed", 0)),
            "rounds": int(
                getattr(args, "num_rounds", 0)
            ),
            "pattern_requested": (
                self.sra_config.requested_pattern
            ),
            "pattern_resolved": (
                self.sra_config.resolved_pattern
            ),
            "nominal_corruption_rate": float(
                self.sra_config.corruption_rate
            ),
            "nominal_restore_fraction": float(
                self.sra_config.restore_fraction
            ),
            **self.sra_stats,
        }

        append_manifest_row(
            result_dir_from_args(args)
            / "sra_corruption_manifest.csv",
            self.sra_manifest_row,
        )

        print(
            "[SRA topology] "
            f"client={int(client_id)} "
            f"dataset={dataset_name} "
            f"pattern={self.sra_config.resolved_pattern} "
            f"corruption={self.sra_config.corruption_rate:.3f} "
            f"restore={self.sra_config.restore_fraction:.3f} "
            f"edges={self.sra_stats['clean_edge_count']}"
            f"->{self.sra_stats['final_edge_count']} "
            f"operator_gap="
            f"{self.sra_stats['final_operator_gap_mean']:.6f}"
        )

    def send_message(self) -> None:
        super().send_message()
        message = self.message_pool[
            f"client_{self.client_id}"
        ]
        message.update(
            {
                "sra_pattern_requested": str(
                    self.sra_config.requested_pattern
                ),
                "sra_pattern_resolved": str(
                    self.sra_config.resolved_pattern
                ),
                "sra_corruption_rate": float(
                    self.sra_config.corruption_rate
                ),
                "sra_restore_fraction": float(
                    self.sra_config.restore_fraction
                ),
                **{
                    f"sra_{key}": value
                    for key, value in self.sra_stats.items()
                },
            }
        )
