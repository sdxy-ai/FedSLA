from openfgl.flcore.base import BaseServer
import torch


class FedSLAServer(BaseServer):
    def __init__(self, args, global_data, data_dir, message_pool, device):
        super().__init__(args, global_data, data_dir, message_pool, device)

    def send_message(self):
        """
        广播全局模型参数给所有客户端
        """
        self.message_pool["server"] = {
            "round": self.message_pool.get("server", {}).get("round", 0),
            "global_state": self.task.model.global_state_dict()
        }
        
    def execute(self):
        """
        按样本数加权聚合全局参数
        """
        # 收集采样客户端的上传
        sampled_clients = self.message_pool["sampled_clients"]
        global_states = []
        num_samples = []
        
        for client_id in sampled_clients:
            key = f"client_{client_id}"
            global_states.append(self.message_pool[key]["global_state"])
            num_samples.append(self.message_pool[key]["num_samples"])
        
        # 加权平均
        total_samples = sum(num_samples)
        avg_state = {}
        
        for key in global_states[0].keys():
            weighted_sum = sum(
                state[key] * (n / total_samples) 
                for state, n in zip(global_states, num_samples)
            )
            avg_state[key] = weighted_sum
        
        # 更新服务器全局模型
        self.task.model.load_global_state_dict(avg_state)
        
        # 下发给客户端
        self.message_pool["server"] = {
            "round": self.message_pool["server"].get("round", 0) + 1,
            "global_state": self.task.model.global_state_dict()
        }