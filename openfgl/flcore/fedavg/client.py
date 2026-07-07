# import torch
# import torch.nn as nn
# from openfgl.flcore.base import BaseClient

# class FedAvgClient(BaseClient):
#     """
#     FedAvgClient implements the client-side logic for the Federated Averaging (FedAvg) algorithm,
#     introduced in the paper "Communication-Efficient Learning of Deep Networks from Decentralized Data"
#     by McMahan et al. (2017). This class extends the BaseClient class and manages local training
#     and communication with the server.

#     The FedAvg algorithm allows clients to train models locally on their data and send the 
#     updated model parameters to the server for aggregation, enabling efficient learning in 
#     decentralized environments.

#     Attributes:
#         None (inherits attributes from BaseClient)
#     """
    
#     def __init__(self, args, client_id, data, data_dir, message_pool, device):
#         """
#         Initializes the FedAvgClient.

#         Attributes:
#             args (Namespace): Arguments containing model and training configurations.
#             client_id (int): ID of the client.
#             data (object): Data specific to the client's task.
#             data_dir (str): Directory containing the data.
#             message_pool (object): Pool for managing messages between client and server.
#             device (torch.device): Device to run the computations on.
#         """
#         super(FedAvgClient, self).__init__(args, client_id, data, data_dir, message_pool, device)
            
        
#     def execute(self):
#         """
#         Executes the local training process. This method first synchronizes the local model
#         with the global model parameters received from the server, and then trains the model
#         on the client's local data.
#         """
#         with torch.no_grad():
#             for (local_param, global_param) in zip(self.task.model.parameters(), self.message_pool["server"]["weight"]):
#                 local_param.data.copy_(global_param)

#         self.task.train()

#     def send_message(self):
#         """
#         Sends a message to the server containing the model parameters after training
#         and the number of samples in the client's dataset.
#         """
#         self.message_pool[f"client_{self.client_id}"] = {
#                 "num_samples": self.task.num_samples,
#                 "weight": list(self.task.model.parameters())
#             }
        
        
import torch
from openfgl.flcore.base import BaseClient


class FedAvgClient(BaseClient):
    """
    FedAvg client.

    修改点：
    1. 兼容 graph_fl_cross_domain 下 server 第 0 轮没有全局模型的情况；
    2. server_weight 为 None 时，client 使用自己的初始化模型直接训练；
    3. 接收 server 参数时，做 shape 检查，避免跨域输入维度不一致时报错；
    4. 上传时使用 detach().clone()，避免上传 Parameter 引用。
    """

    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super(FedAvgClient, self).__init__(
            args, client_id, data, data_dir, message_pool, device
        )

    def execute(self):
        """
        同步 server 全局参数，然后本地训练。
        cross-domain 第 0 轮 server 可能没有模型，此时 server_weight=None，
        直接跳过同步，用本地初始化模型训练。
        """
        server_msg = self.message_pool.get("server", {})
        server_weight = server_msg.get("weight", None)

        if server_weight is not None:
            with torch.no_grad():
                for local_param, global_param in zip(
                    self.task.model.parameters(), server_weight
                ):
                    # 跨域时输入层等参数 shape 可能不一致，跳过不匹配参数
                    if local_param.shape == global_param.shape:
                        local_param.data.copy_(
                            global_param.to(local_param.device)
                        )

        self.task.train()

    def send_message(self):
        """
        上传本地模型参数和样本数。
        注意：上传 tensor clone，不上传 Parameter 引用。
        """
        self.message_pool[f"client_{self.client_id}"] = {
            "num_samples": self.task.num_samples,
            "weight": [
                p.detach().clone()
                for p in self.task.model.parameters()
            ],
        }        