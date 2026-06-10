# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch_geometric.nn import MessagePassing, global_mean_pool
# from torch_geometric.utils import add_self_loops, degree
# from torch_geometric.loader import DataLoader
# import openfgl.config as config
# from openfgl.data.distributed_dataset_loader import FGLDataset
# from copy import deepcopy

# # ========== 1. 加载 OpenFGL 的 Graph-FL 数据 ==========
# args = config.args
# args.root = "./data"
# args.scenario = "graph_fl"
# args.dataset = ["PROTEINS"]
# args.simulation_mode = "graph_fl_label_skew"
# args.skew_alpha = 0.5
# args.task = "graph_cls"
# args.num_clients = 5
# args.model = ["gin"]
# args.metrics = ["accuracy"]

# # 加载数据
# fgl_dataset = FGLDataset(args)
# client_data = fgl_dataset.local_data

# client_loaders = []
# for i in range(args.num_clients):
#     loader = DataLoader(client_data[i], batch_size=32, shuffle=True)
#     client_loaders.append(loader)

# print(f"Loaded {args.num_clients} clients, dataset: {args.dataset[0]}")

# # ========== 2. 逐阶谱门控 ChebConv ==========
# class FedSLAChebConv(MessagePassing):
#     """
#     逐阶 Chebyshev 图卷积 + 低秩谱域 Adapter
#     每阶 T_k(L)X 的输出通过 Theta_i[k] 做通道级门控
#     """
#     def __init__(self, in_channels, out_channels, K=5, r=4):
#         super().__init__(aggr='add')
#         self.K = K
#         self.out_channels = out_channels
        
#         # 逐阶线性变换：每阶 k 一个 (in_channels -> out_channels)
#         self.lins = nn.ModuleList([
#             nn.Linear(in_channels, out_channels) for _ in range(K+1)
#         ])
        
#         # 全局谱门控系数 Theta_g: (K+1, out_channels)
#         self.Theta_g = nn.Parameter(torch.ones(K+1, out_channels))
        
#         # 低秩 Adapter: A(K+1, r), B(r, out_channels)
#         self.A = nn.Parameter(torch.randn(K+1, r) * 0.01)
#         self.B = nn.Parameter(torch.randn(r, out_channels) * 0.01)
        
#     def forward(self, x, edge_index, edge_weight=None):
#         num_nodes = x.size(0)
        
#         # 添加自环，构建归一化拉普拉斯矩阵的 propagation
#         edge_index, edge_weight = add_self_loops(edge_index, edge_weight, num_nodes)
#         row, col = edge_index
#         deg = degree(row, num_nodes, dtype=x.dtype)
#         deg_inv_sqrt = deg.pow(-0.5)
#         deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
#         norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
#         if edge_weight is not None:
#             norm = norm * edge_weight
        
#         # 计算各阶 Chebyshev 多项式 T_k(L)X
#         xs = [x]  # T_0 = X
        
#         if self.K > 0:
#             # T_1 = L_norm @ X = X - D^{-1/2} A D^{-1/2} X
#             x_prop = self.propagate(edge_index, x=x, norm=norm)
#             xs.append(x - x_prop)
        
#         for k in range(2, self.K+1):
#             # T_k = 2 L_norm T_{k-1} - T_{k-2}
#             x_prop = self.propagate(edge_index, x=xs[-1], norm=norm)
#             x_k = 2 * (xs[-1] - x_prop) - xs[-2]
#             xs.append(x_k)
        
#         # 逐阶应用线性变换 + 个性化谱门控
#         out = 0
#         Theta_i = self.Theta_g + self.A @ self.B  # [K+1, out_channels]
        
#         for k in range(self.K+1):
#             h_k = self.lins[k](xs[k])  # [N, out_channels]
#             gate = Theta_i[k]          # [out_channels]
#             out += h_k * gate          # 广播乘法
        
#         return out
    
#     def message(self, x_j, norm):
#         return norm.view(-1, 1) * x_j

# class FedSLAModel(nn.Module):
#     """2层 FedSLA ChebConv + 全局池化 + 分类头"""
#     def __init__(self, in_channels, hidden_channels, out_channels, num_classes, K=5, r=4):
#         super().__init__()
#         self.conv1 = FedSLAChebConv(in_channels, hidden_channels, K, r)
#         self.conv2 = FedSLAChebConv(hidden_channels, hidden_channels, K, r)
#         self.fc = nn.Linear(hidden_channels, num_classes)
        
#     def forward(self, data):
#         x, edge_index, batch = data.x, data.edge_index, data.batch
        
#         x = self.conv1(x, edge_index)
#         x = F.relu(x)
#         x = F.dropout(x, p=0.5, training=self.training)
        
#         x = self.conv2(x, edge_index)
#         x = F.relu(x)
        
#         x = global_mean_pool(x, batch)
#         x = self.fc(x)
#         return x

# # ========== 3. 参数分离：全局 vs 本地 ==========
# def get_model_parts(model):
#     global_params = []
#     local_params = []
#     for name, param in model.named_parameters():
#         if name.endswith('.A') or name.endswith('.B'):
#             local_params.append(param)
#         else:
#             global_params.append(param)
#     return global_params, local_params

# # ========== 4. 训练工具函数 ==========
# def train_epoch(model, loader, optimizer, device, lambda_spec=0.0):
#     model.train()
#     total_loss = 0
#     correct = 0
#     total = 0
    
#     for data in loader:
#         data = data.to(device)
#         optimizer.zero_grad()
#         out = model(data)
#         loss = F.cross_entropy(out, data.y)
        
#         # 谱正则：约束 Adapter 不要过度偏离全局 Theta_g
#         if lambda_spec > 0:
#             spec_reg = 0
#             for module in model.modules():
#                 if isinstance(module, FedSLAChebConv):
#                     Theta_i = module.Theta_g + module.A @ module.B
#                     diff = (Theta_i - module.Theta_g).pow(2).mean()
#                     spec_reg += diff
#             loss = loss + lambda_spec * spec_reg
        
#         loss.backward()
#         optimizer.step()
        
#         total_loss += loss.item()
#         pred = out.argmax(dim=1)
#         correct += (pred == data.y).sum().item()
#         total += data.y.size(0)
    
#     return total_loss / len(loader), correct / total

# @torch.no_grad()
# def eval_model(model, loader, device):
#     model.eval()
#     correct = 0
#     total = 0
#     for data in loader:
#         data = data.to(device)
#         out = model(data)
#         pred = out.argmax(dim=1)
#         correct += (pred == data.y).sum().item()
#         total += data.y.size(0)
#     return correct / total

# # ========== 5. 联邦训练主循环（改进版） ==========
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# print(f"Using device: {device}")

# # 超参
# hidden_dim = 64
# K = 5
# r = 4
# lr = 0.001
# E_a = 3       # Adapter 训练步数（增加）
# E_g = 2       # 全局参数训练步数（减少）
# comm_rounds = 20
# lambda_spec = 0.01  # 谱正则权重

# # 获取维度信息
# sample_data = client_data[0][0]
# in_channels = sample_data.x.shape[1]
# num_classes = int(max([d.y.max().item() for d in client_data[0]]) + 1)

# # 初始化全局模型
# global_model = FedSLAModel(in_channels, hidden_dim, hidden_dim, num_classes, K, r).to(device)

# # 联邦训练
# for round_idx in range(comm_rounds):
#     local_weights = []
    
#     for client_id in range(args.num_clients):
#         local_model = deepcopy(global_model).to(device)
#         global_params, local_params = get_model_parts(local_model)
#         loader = client_loaders[client_id]
        
#         # ===== 阶段 1：固定全局参数，训练本地 Adapter =====
#         for p in global_params:
#             p.requires_grad = False
#         for p in local_params:
#             p.requires_grad = True
            
#         opt_local = torch.optim.Adam(local_params, lr=lr)
        
#         for _ in range(E_a):
#             train_epoch(local_model, loader, opt_local, device, lambda_spec=0)  # Adapter 阶段不加正则
        
#         # ===== 阶段 2：固定 Adapter，训练全局参数副本 =====
#         for p in global_params:
#             p.requires_grad = True
#         for p in local_params:
#             p.requires_grad = False
            
#         opt_global = torch.optim.Adam(global_params, lr=lr)
        
#         for _ in range(E_g):
#             loss, acc = train_epoch(local_model, loader, opt_global, device, lambda_spec=lambda_spec)
        
#         # 提取全局参数更新
#         global_state = {k: v.cpu().clone() for k, v in local_model.state_dict().items() 
#                        if not (k.endswith('.A') or k.endswith('.B'))}
#         local_weights.append(global_state)
        
#         # 打印
#         val_acc = eval_model(local_model, loader, device)
#         if client_id == 0:
#             print(f"Round {round_idx} | Client {client_id} | Loss: {loss:.4f} | Train Acc: {acc:.4f} | Val Acc: {val_acc:.4f}")
    
#     # 服务器聚合：简单平均
#     avg_state = {}
#     for key in local_weights[0].keys():
#         avg_state[key] = sum(w[key] for w in local_weights) / args.num_clients
    
#     global_model.load_state_dict(avg_state, strict=False)

# # ========== 6. 最终测试 ==========
# print("\n" + "="*50)
# print("Final Evaluation")
# print("="*50)

# for client_id in range(args.num_clients):
#     local_model = deepcopy(global_model).to(device)
#     loader = client_loaders[client_id]
    
#     _, local_params = get_model_parts(local_model)
#     for p in local_params:
#         p.requires_grad = True
#     opt = torch.optim.Adam(local_params, lr=lr)
    
#     # 推理前微调 Adapter
#     for _ in range(5):
#         train_epoch(local_model, loader, opt, device, lambda_spec=0)
    
#     acc = eval_model(local_model, loader, device)
#     print(f"Client {client_id} | Test Acc: {acc:.4f}")

# print("\nFedSLA 改进版验证完成！")

import torch
import torch.nn as nn
from openfgl.utils.basic_utils import load_task


class BaseClient:
    """
    Base class for a client in a federated learning setup.

    Attributes:
        args (Namespace): Arguments containing model and training configurations.
        client_id (int): ID of the client.
        message_pool (object): Pool for managing messages between client and server.
        device (torch.device): Device to run the computations on.
        task (object): Task-specific data and functions loaded via the `load_task` utility.
        personalized (bool): Flag to indicate if the client is using a personalized algorithm.
    """
    def __init__(self, args, client_id, data, data_dir, message_pool, device, personalized=False):
        """
        Initialize the BaseClient with provided arguments and data.

        Args:
            args (Namespace): Arguments containing model and training configurations.
            client_id (int): ID of the client.
            data (object): Data specific to the client's task.
            data_dir (str): Directory containing the data.
            message_pool (object): Pool for managing messages between client and server.
            device (torch.device): Device to run the computations on.
            personalized (bool, optional): Flag to indicate if the client is using a personalized algorithm. Defaults to False.
        """
        self.args = args
        self.client_id = client_id
        self.message_pool = message_pool
        self.device = device
        self.task = load_task(args, client_id, data, data_dir, device)
        self.personalized = personalized
    
    def execute(self):
        """
        Client local execution. This method should be implemented by subclasses.
        """
        raise NotImplementedError

    def send_message(self):
        """
        Send a message to the server. This method should be implemented by subclasses.
        """
        raise NotImplementedError



class BaseServer:
    """
    Base class for a server in a federated learning setup.

    Attributes:
        args (Namespace): Arguments containing model and training configurations.
        message_pool (object): Pool for managing messages between client and server.
        device (torch.device): Device to run the computations on.
        task (object): Task-specific data and functions loaded via the `load_task` utility.
        personalized (bool): Flag to indicate if the server is using a personalized algorithm.
    """
    
    def __init__(self, args, global_data, data_dir, message_pool, device, personalized=False):
        """
        Initialize the BaseServer with provided arguments and data.

        Args:
            args (Namespace): Arguments containing model and training configurations.
            global_data (object): Global data accessible to the server.
            data_dir (str): Directory containing the data.
            message_pool (object): Pool for managing messages between client and server.
            device (torch.device): Device to run the computations on.
            personalized (bool, optional): Flag to indicate if the server is using a personalized algorithm. Defaults to False.
        """
        self.args = args
        self.message_pool = message_pool
        self.device = device
        self.task = load_task(args, None, global_data, data_dir, device)
        self.personalized = personalized
   
    def execute(self):
        """
        Server global execution. This method should be implemented by subclasses.
        """
        raise NotImplementedError

    def send_message(self):
        """
        Send messages to clients. This method should be implemented by subclasses.
        """
        raise NotImplementedError
    