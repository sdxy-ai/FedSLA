# import torch
# import copy
# from openfgl.flcore.base import BaseServer


# class FedProxServer(BaseServer):
#     """
#     FedProxServer is a server implementation for the Federated Proximal (FedProx) framework, 
#     introduced in the paper "Federated Optimization in Heterogeneous Networks." This server 
#     is responsible for aggregating model parameters from multiple clients and updating the 
#     global model based on these aggregated parameters.

#     Attributes:
#         None
#     """
    
    
#     def __init__(self, args, global_data, data_dir, message_pool, device):
#         """
#         Initializes the FedProxServer.

#         Args:
#             args (Namespace): Arguments containing model and training configurations.
#             global_data (object): Global dataset accessible by the server.
#             data_dir (str): Directory containing the data.
#             message_pool (object): Pool for managing messages between server and clients.
#             device (torch.device): Device to run the computations on.
#         """
#         super(FedProxServer, self).__init__(args, global_data, data_dir, message_pool, device)

   
   
#     def execute(self):
#         """
#         Executes the server-side operations for aggregating model parameters from clients. 
#         The global model is updated as a weighted average of the model parameters from 
#         sampled clients, where the weights are proportional to the number of samples 
#         each client used during training.
#         """
#         with torch.no_grad():
#             num_tot_samples = sum([self.message_pool[f"client_{client_id}"]["num_samples"] for client_id in self.message_pool[f"sampled_clients"]])
#             for it, client_id in enumerate(self.message_pool["sampled_clients"]):
#                 weight = self.message_pool[f"client_{client_id}"]["num_samples"] / num_tot_samples
                
#                 for (local_param, global_param) in zip(self.message_pool[f"client_{client_id}"]["weight"], self.task.model.parameters()):
#                     if it == 0:
#                         global_param.data.copy_(weight * local_param)
#                     else:
#                         global_param.data += weight * local_param
        
        
        
#     def send_message(self):
#         """
#         Sends a message to the clients containing the updated global model parameters. 
#         This information is used by the clients to synchronize their local models with the global model.

#         The message includes:
#             - weight: The updated global model parameters.
#         """
#         self.message_pool["server"] = {
#             "weight": list(self.task.model.parameters())
#         }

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