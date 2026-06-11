from openfgl.flcore.base import BaseServer
from openfgl.model.fedsla_cheb import FedSLAGNN
import torch


class FedSLAServer(BaseServer):
    def __init__(self, args, global_data, data_dir, message_pool, device):
        super().__init__(args, global_data, data_dir, message_pool, device)
        # 跨域模式下 server data=None，model 不存在，标记为未初始化
        if not hasattr(self.task, 'model') or self.task.model is None:
            self.task.model = None

    def _init_model_from_state(self, state_dict):
        """从第一个客户端上传的状态推断维度并创建全局模型"""
        if self.task.model is not None:
            return
        
        # 推断 hid_dim 和 num_classes 从 fc.weight
        fc_weight = None
        for k, v in state_dict.items():
            if 'fc.weight' in k:
                fc_weight = v
                break
        
        if fc_weight is None:
            raise RuntimeError("Cannot infer model dimensions from client state")
        
        num_classes = fc_weight.shape[0]
        hid_dim = fc_weight.shape[1]
        
        # 推断 input_dim 从 conv1.cheb 的权重
        input_dim = 1
        for k, v in state_dict.items():
            if 'conv1.cheb' in k and 'weight' in k:
                # ChebConv weight shape: [out_channels, in_channels, K] 或 [out_channels, in_channels]
                input_dim = v.shape[1]
                break
        
        self.task.model = FedSLAGNN(
            in_channels=input_dim,
            hidden_channels=hid_dim,
            num_classes=num_classes,
            K=getattr(self.args, 'cheb_k', 5),
            r=getattr(self.args, 'adapter_rank', 4),
            dropout=self.args.dropout
        ).to(self.device)
        
        # 用第一个客户端状态初始化
        self.task.model.load_global_state_dict(state_dict)

    def send_message(self):
        # 第一轮：模型尚未创建，广播空状态
        if self.task.model is None:
            self.message_pool["server"] = {
                "round": 0,
                "global_state": {}
            }
        else:
            self.message_pool["server"] = {
                "round": self.message_pool.get("server", {}).get("round", 0),
                "global_state": self.task.model.global_state_dict()
            }

    def execute(self):
        sampled_clients = self.message_pool["sampled_clients"]
        global_states = []
        num_samples = []

        for client_id in sampled_clients:
            key = f"client_{client_id}"
            global_states.append(self.message_pool[key]["global_state"])
            num_samples.append(self.message_pool[key]["num_samples"])

        if len(global_states) == 0:
            return

        # 延迟初始化：第一轮收到客户端上传后才创建模型
        if self.task.model is None:
            self._init_model_from_state(global_states[0])

        # 加权聚合
        total_samples = sum(num_samples)
        avg_state = {}

        for key in global_states[0].keys():
            weighted_sum = sum(
                state[key] * (n / total_samples)
                for state, n in zip(global_states, num_samples)
            )
            avg_state[key] = weighted_sum

        self.task.model.load_global_state_dict(avg_state)

        self.message_pool["server"] = {
            "round": self.message_pool.get("server", {}).get("round", 0) + 1,
            "global_state": self.task.model.global_state_dict()
        }