import json
import os
from pathlib import Path
import torch
import torch.nn as nn
from openfgl.flcore.base import BaseClient
import numpy as np
from openfgl.flcore.gcfl_plus.models import GIN


class GCFLPlusClient(BaseClient):
    """
    GCFLPlusClient implements the client-side functionality for the Federated Graph Classification framework (GCFL+).
    This client is designed to operate on non-IID graphs and includes personalized training, weight updating, and 
    message passing functionalities. It builds on a Graph Isomorphism Network (GIN) model for graph classification tasks.

    Attributes:
        task (object): The task object containing the model and data configurations.
        W (dict): A dictionary containing the current model parameters.
        dW (dict): A dictionary to store the differences between the current and previous model parameters.
        W_old (dict): A dictionary to store a copy of the model parameters before training.
        gconvNames (list): A list of the names of the graph convolution layers in the model, which are updated during training.
    """
    
    
    
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        """
        Initializes the GCFLPlusClient with the provided arguments, data, and device.

        Args:
            args (Namespace): Arguments containing model and training configurations.
            client_id (int): The unique identifier for the client.
            data (object): The client's local graph data.
            data_dir (str): Directory containing the data.
            message_pool (dict): Pool for managing messages between the client and server.
            device (torch.device): Device on which computations will be performed (e.g., CPU or GPU).
        """
        super(GCFLPlusClient, self).__init__(args, client_id, data, data_dir, message_pool, device, personalized=True)
        self.task.load_custom_model(GIN(nfeat=self.task.num_feats,nhid=self.args.hid_dim,nlayer=self.args.num_layers,nclass=self.task.num_global_classes,dropout=self.args.dropout))

        self.W = {key: value for key, value in self.task.model.named_parameters()}
        self.dW = {key: torch.zeros_like(value) for key, value in self.task.model.named_parameters()}
        self.W_old = {key: value.data.clone() for key, value in self.task.model.named_parameters()}
        self.gconvNames = None
        # for k,v in self.task.model.named_parameters():
        #     if 'convs' in k:
        #         self.gconvNames.append(k)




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


def flatten(w):
    """
    Flattens a dictionary of tensors into a single tensor.

    Args:
        w (dict): A dictionary where the values are tensors.

    Returns:
        torch.Tensor: A flattened tensor containing all elements from the input tensors.
    """
    return torch.cat([v.flatten() for v in w.values()])