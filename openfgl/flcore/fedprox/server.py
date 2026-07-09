import torch
from openfgl.flcore.base import BaseServer


class FedProxServer(BaseServer):
    """
    FedProx server.

    修改点：
    1. 兼容 graph_fl_cross_domain 下 server 没有 model 的情况；
    2. server 只维护 global_weight；
    3. 第 0 轮如果没有 server model，则发送 weight=None；
    4. 聚合时进行 shape 检查，避免跨域输入维度不一致时报错。
    """

    def __init__(self, args, global_data, data_dir, message_pool, device):
        super(FedProxServer, self).__init__(
            args, global_data, data_dir, message_pool, device
        )

        self.server_has_model = hasattr(self.task, "model")
        self.global_weight = None
        self.round = 0

    def send_message(self):
        """
        向客户端广播全局参数。
        如果 cross-domain 下 server 没有模型，第一轮发送 None。
        """
        if self.global_weight is None:
            if self.server_has_model:
                self.global_weight = [
                    p.detach().clone()
                    for p in self.task.model.parameters()
                ]
            else:
                self.global_weight = None

        self.message_pool["server"] = {
            "round": self.round,
            "weight": self.global_weight,
        }

    def execute(self):
        """
        聚合客户端上传参数。
        """
        sampled_clients = self.message_pool["sampled_clients"]

        client_weights = []
        num_samples = []

        for client_id in sampled_clients:
            key = f"client_{client_id}"

            if key not in self.message_pool:
                continue

            if "weight" not in self.message_pool[key]:
                continue

            client_weights.append(self.message_pool[key]["weight"])
            num_samples.append(self.message_pool[key]["num_samples"])

        if len(client_weights) == 0:
            return

        total_samples = float(sum(num_samples))
        avg_weight = []

        num_params = len(client_weights[0])

        for param_id in range(num_params):
            first_param = client_weights[0][param_id]

            if not torch.is_floating_point(first_param):
                avg_weight.append(first_param.detach().clone())
                continue

            same_shape = all(
                weight[param_id].shape == first_param.shape
                for weight in client_weights
            )

            if not same_shape:
                # 跨域输入层可能 shape 不一致，先取第一个客户端参数。
                # 更严谨做法是统一输入维度或私有化输入层。
                avg_weight.append(first_param.detach().clone())
                continue

            avg_param = torch.zeros_like(first_param)

            for weight, n in zip(client_weights, num_samples):
                avg_param += weight[param_id] * (float(n) / total_samples)

            avg_weight.append(avg_param.detach().clone())

        self.global_weight = avg_weight

        if self.server_has_model:
            with torch.no_grad():
                for server_param, avg_param in zip(
                    self.task.model.parameters(), self.global_weight
                ):
                    if server_param.shape == avg_param.shape:
                        server_param.data.copy_(avg_param.to(server_param.device))

        self.round += 1

        self.message_pool["server"] = {
            "round": self.round,
            "weight": self.global_weight,
        }