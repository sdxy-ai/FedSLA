from openfgl.flcore.base import BaseServer

import torch


class FedSSPServer(BaseServer):
    """
    FedSSP server for OpenFGL.

    It directly averages:
    1. shared generic spectral parameters;
    2. local graph feature means.

    Direct averaging follows FedSSP's cross-domain design, where sample-size
    weighted aggregation may let large datasets dominate collaboration.
    """

    def __init__(self, args, global_data, data_dir, message_pool, device):
        super().__init__(args, global_data, data_dir, message_pool, device)

        self.task.model = None
        self.personalized = True

        self.global_state = None
        self.global_consensus = torch.zeros(args.hid_dim, device=device)
        self.has_global_consensus = False
        self.round = 0

    def send_message(self):
        self.message_pool["server"] = {
            "round": self.round,
            "global_state": self.global_state if self.global_state is not None else {},
            "global_consensus": self.global_consensus.detach().cpu(),
            "has_global_consensus": self.has_global_consensus,
        }

    def execute(self):
        sampled_clients = self.message_pool["sampled_clients"]

        global_states = []
        local_means = []

        for client_id in sampled_clients:
            key = f"client_{client_id}"

            if key not in self.message_pool:
                continue

            client_msg = self.message_pool[key]

            state = client_msg.get("global_state", {})
            local_mean = client_msg.get("local_graph_mean", None)

            if state:
                global_states.append(state)

            if local_mean is not None:
                local_means.append(local_mean)

        if len(global_states) > 0:
            self.global_state = self._average_state_dicts(global_states)

        if len(local_means) > 0:
            means = [
                m.to(self.device).float()
                for m in local_means
            ]

            self.global_consensus = torch.stack(means, dim=0).mean(dim=0).detach()
            self.has_global_consensus = True

        self.round += 1

        self.message_pool["server"] = {
            "round": self.round,
            "global_state": self.global_state if self.global_state is not None else {},
            "global_consensus": self.global_consensus.detach().cpu(),
            "has_global_consensus": self.has_global_consensus,
        }

    def _average_state_dicts(self, states):
        if len(states) == 0:
            return {}

        common_keys = set(states[0].keys())

        for state in states[1:]:
            common_keys &= set(state.keys())

        avg_state = {}

        for key in sorted(common_keys):
            first_value = states[0][key]

            if not torch.is_floating_point(first_value):
                avg_state[key] = first_value.detach().clone()
                continue

            avg_value = torch.zeros_like(first_value).to(self.device).float()

            for state in states:
                avg_value += state[key].to(self.device).float() / float(len(states))

            avg_state[key] = avg_value.detach().cpu()

        return avg_state