from openfgl.flcore.base import BaseServer
import torch


class FedSLAServer(BaseServer):
    """
    FedSLA server only maintains a global_state dict.

    This avoids constructing a server-side FedSLAGNN, which is especially useful
    for cross-domain graph classification where clients may have different
    input feature dimensions and private input layers.
    """
    def __init__(self, args, global_data, data_dir, message_pool, device):
        super().__init__(args, global_data, data_dir, message_pool, device)

        # Do not rely on a server-side forward model.
        self.task.model = None
        self.global_state = None
        self.round = 0

    def send_message(self):
        self.message_pool["server"] = {
            "round": self.round,
            "global_state": self.global_state if self.global_state is not None else {},
        }

    def execute(self):
        sampled_clients = self.message_pool["sampled_clients"]

        global_states = []
        num_samples = []

        for client_id in sampled_clients:
            key = f"client_{client_id}"
            if key not in self.message_pool:
                continue

            state = self.message_pool[key].get("global_state", {})
            n = self.message_pool[key].get("num_samples", 0)

            if state and n > 0:
                global_states.append(state)
                num_samples.append(n)

        if len(global_states) == 0:
            return

        common_keys = set(global_states[0].keys())

        for state in global_states[1:]:
            common_keys &= set(state.keys())

        avg_state = {}

        agg_weight = getattr(self.args, "agg_weight", "sample")

        if agg_weight not in ["sample", "uniform"]:
            raise ValueError(f"Unsupported agg_weight: {agg_weight}")

        total_samples = float(sum(num_samples))

        for key in sorted(common_keys):
            first_value = global_states[0][key]

            if not torch.is_floating_point(first_value):
                avg_state[key] = first_value.detach().clone()
                continue

            avg_value = torch.zeros_like(first_value)

            for state, n in zip(global_states, num_samples):
                if agg_weight == "sample":
                    weight = float(n) / total_samples
                else:
                    weight = 1.0 / float(len(global_states))

                avg_value += state[key].to(avg_value.device) * weight

            avg_state[key] = avg_value.detach().clone()

        self.global_state = avg_state
        self.round += 1

        self.message_pool["server"] = {
            "round": self.round,
            "global_state": self.global_state,
        }
