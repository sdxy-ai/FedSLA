import torch
from torch_geometric.loader import DataLoader

from openfgl.flcore.base import BaseClient
from openfgl.flcore.fedstar._utils import init_structure_encoding
from openfgl.flcore.fedstar.gin_dc import DecoupledGIN
from openfgl.flcore.fedstar.fedstar_config import config


class FedStarClient(BaseClient):
    """
    FedStar client adapted to GraphClsTask canonical splits and
    cached graph batches.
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
            personalized=True,
        )

        self.n_rw = int(
            getattr(args, "fedstar_n_rw", config["n_rw"])
        )
        self.n_dg = int(
            getattr(args, "fedstar_n_dg", config["n_dg"])
        )
        self.type_init = str(
            getattr(
                args,
                "fedstar_type_init",
                config["type_init"],
            )
        )

        if self.type_init not in {"rw", "dg", "rw_dg"}:
            raise ValueError(
                "fedstar_type_init must be one of "
                "{'rw', 'dg', 'rw_dg'}, "
                f"got {self.type_init!r}"
            )

        # Important: retain the original PyG dataset object because
        # GraphClsTask evaluation requires dataset.num_global_classes.
        original_data = self.task.data

        input_dim = int(self.task.num_feats)
        output_dim = int(self.task.num_global_classes)

        # init_structure_encoding returns a Python list of Data objects.
        # Use it only as the loader source; do not overwrite task.data.
        encoded_data = init_structure_encoding(
            self.n_rw,
            self.n_dg,
            original_data,
            self.type_init,
        )

        if len(encoded_data) != len(original_data):
            raise RuntimeError(
                "FedStar structural encoding changed dataset length: "
                f"before={len(original_data)}, "
                f"after={len(encoded_data)}"
            )

        train_idx = torch.nonzero(
            self.task.train_mask,
            as_tuple=False,
        ).view(-1).tolist()

        val_idx = torch.nonzero(
            self.task.val_mask,
            as_tuple=False,
        ).view(-1).tolist()

        test_idx = torch.nonzero(
            self.task.test_mask,
            as_tuple=False,
        ).view(-1).tolist()

        def make_loader(indices, split_offset):
            generator = torch.Generator()
            generator.manual_seed(
                self.task._loader_seed(split_offset)
            )

            graphs = [
                encoded_data[int(index)]
                for index in indices
            ]

            return DataLoader(
                graphs,
                batch_size=self.args.batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=False,
                generator=generator,
            )

        rebuilt_data = {
            # Keep the original dataset metadata here.
            "data": original_data,
            "train_dataloader": make_loader(
                train_idx,
                split_offset=1,
            ),
            "val_dataloader": make_loader(
                val_idx,
                split_offset=2,
            ),
            "test_dataloader": make_loader(
                test_idx,
                split_offset=3,
            ),
            "train_mask": self.task.train_mask,
            "val_mask": self.task.val_mask,
            "test_mask": self.task.test_mask,
        }

        # Cache the encoded batches once.
        self.task._cache_split_loaders_inplace(
            rebuilt_data
        )

        # Training reads processed_data; evaluation reads splitted_data.
        # Both must use the encoded batches.
        self.task.splitted_data = rebuilt_data
        self.task.processed_data = rebuilt_data

        self.task.train_dataloader = rebuilt_data[
            "train_dataloader"
        ]
        self.task.val_dataloader = rebuilt_data[
            "val_dataloader"
        ]
        self.task.test_dataloader = rebuilt_data[
            "test_dataloader"
        ]

        self.task.load_custom_model(
            DecoupledGIN(
                input_dim=input_dim,
                hid_dim=self.args.hid_dim,
                output_dim=output_dim,
                n_se=self.n_rw + self.n_dg,
                num_layers=self.args.num_layers,
                dropout=self.args.dropout,
            ).to(self.device)
        )

        first_batch = next(
            iter(
                self.task.processed_data[
                    "train_dataloader"
                ]
            )
        )

        if not hasattr(first_batch, "stc_enc"):
            raise RuntimeError(
                "FedStar structural encoding is missing "
                "from the training batch."
            )

        expected_dim = self.n_rw + self.n_dg

        if int(first_batch.stc_enc.shape[-1]) != expected_dim:
            raise RuntimeError(
                "Unexpected FedStar encoding dimension: "
                f"expected={expected_dim}, "
                f"actual={first_batch.stc_enc.shape[-1]}"
            )

    def get_custom_loss_fn(self):
        def custom_loss_fn(
            embedding,
            logits,
            label,
            mask,
        ):
            del embedding
            return torch.nn.functional.nll_loss(
                logits[mask],
                label[mask],
            )

        return custom_loss_fn

    def execute(self):
        with torch.no_grad():
            global_shared_weight = self.message_pool[
                "server"
            ]["weight"]

            for name, parameter in (
                self.task.model.state_dict().items()
            ):
                if "_s" in name:
                    parameter.copy_(
                        global_shared_weight[name]
                    )

        self.task.loss_fn = (
            self.get_custom_loss_fn()
        )
        self.task.train()

    def send_message(self):
        # FedStar shares only structural parameters.
        shared_weight = {
            name: value.detach().clone()
            for name, value in (
                self.task.model.state_dict().items()
            )
            if "_s" in name
        }

        self.message_pool[
            f"client_{self.client_id}"
        ] = {
            "num_samples": self.task.num_samples,
            "weight": shared_weight,
        }