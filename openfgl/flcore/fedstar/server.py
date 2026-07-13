import torch
from openfgl.flcore.base import BaseServer
from openfgl.flcore.fedstar._utils import init_structure_encoding
from openfgl.flcore.fedstar.gin_dc import serverGIN_dc,DecoupledGIN
from openfgl.flcore.fedstar.fedstar_config import config
from torch_geometric.loader import DataLoader
from types import SimpleNamespace


class FedStarServer(BaseServer):
    def __init__(
        self,
        args,
        global_data,
        data_dir,
        message_pool,
        device,
    ):
        # FEDSTAR_SERVER_NO_GLOBAL_TASK_V1
        # FedStar is evaluated with personalized client models.
        # Its server only stores and aggregates structural
        # parameters, so no global GraphClsTask is required.
        self.args = args
        self.message_pool = message_pool
        self.device = device
        self.personalized = True

        self.n_rw = int(
            getattr(
                args, "fedstar_n_rw", config["n_rw"]
            )
        )
        self.n_dg = int(
            getattr(
                args, "fedstar_n_dg", config["n_dg"]
            )
        )

        shared_model = serverGIN_dc(
            n_se=self.n_rw + self.n_dg,
            num_layers=self.args.num_layers,
            hid_dim=self.args.hid_dim,
        ).to(self.device)

        # Preserve the existing self.task.model interface used
        # by execute() and send_message().
        self.task = SimpleNamespace(
            model=shared_model,
        )





    def execute(self):
        """
        Executes the model aggregation process on the server.

        The server collects the model weights from the sampled clients, aggregates them using 
        weighted averaging based on the number of samples each client has, and updates the 
        global model's structural knowledge parameters.
        """
        with torch.no_grad():
            num_tot_samples = sum([self.message_pool[f"client_{client_id}"]["num_samples"] for client_id in
                                   self.message_pool[f"sampled_clients"]])
            for it, client_id in enumerate(self.message_pool["sampled_clients"]):
                weight = self.message_pool[f"client_{client_id}"]["num_samples"] / num_tot_samples
                local_weight = self.message_pool[f"client_{client_id}"]["weight"]

                for k,v in self.task.model.state_dict().items():
                    if '_s' in k:
                        if it == 0:
                            v.data.copy_(weight * local_weight[k])
                        else:
                            v.data += weight * local_weight[k]



    def send_message(self):
        shared_weight = {
            name: value.detach().clone()
            for name, value in (
                self.task.model.state_dict().items()
            )
            if "_s" in name
        }

        self.message_pool["server"] = {
            "weight": shared_weight,
        }