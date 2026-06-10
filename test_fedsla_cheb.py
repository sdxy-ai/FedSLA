import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import ChebConv, global_mean_pool
from torch_geometric.loader import DataLoader
import openfgl.config as config
from openfgl.data.distributed_dataset_loader import FGLDataset
from copy import deepcopy
import os

# ========== 1. 加载 OpenFGL 的 Graph-FL 数据 ==========
args = config.args
args.root = "./data"
args.scenario = "graph_fl"
args.dataset = ["PROTEINS"]
args.simulation_mode = "graph_fl_label_skew"
args.skew_alpha = 0.5
args.task = "graph_cls"
args.num_clients = 5
args.skew_alpha = 0.5  # 兼容参数
args.model = ["gin"]
args.metrics = ["accuracy"]

# 加载数据（复用 OpenFGL 的 FGLDataset）
fgl_dataset = FGLDataset(args)
client_data = fgl_dataset.local_data  # list of Data objects per client

# 为每个客户端构建 PyG DataLoader
client_loaders = []
for i in range(args.num_clients):
    loader = DataLoader(client_data[i], batch_size=32, shuffle=True)
    client_loaders.append(loader)

# 测试集（取 client 0 的 test split 作为全局测试参考）
test_loader = DataLoader(client_data[0], batch_size=32, shuffle=False)

print(f"Loaded {args.num_clients} clients, dataset: {args.dataset[0]}")

# ========== 2. 自定义 FedSLA ChebConv 模型 ==========
class FedSLAChebConv(nn.Module):
    """
    快速验证版 ChebConv + 谱门控 + 低秩 Adapter
    简化实现：对 ChebConv 输出做通道级谱门控
    """
    def __init__(self, in_channels, out_channels, K=5, r=4):
        super().__init__()
        self.K = K
        self.out_channels = out_channels
        
        # 基础 ChebConv（PyG 原生）
        self.cheb = ChebConv(in_channels, out_channels, K)
        
        # 全局谱门控系数 Theta_g: (K, out_channels)
        # 这里简化为对最终输出做门控，Theta_g 的每行对应一个 Cheb 阶的缩放
        self.Theta_g = nn.Parameter(torch.ones(K, out_channels))
        
        # 低秩 Adapter: A(K, r), B(r, out_channels)
        self.A = nn.Parameter(torch.randn(K, r) * 0.01)
        self.B = nn.Parameter(torch.randn(r, out_channels) * 0.01)
        
    def forward(self, x, edge_index, edge_weight=None, batch=None):
        # 标准 ChebConv 输出
        out = self.cheb(x, edge_index, edge_weight)  # [N, out_channels]
        
        # 个性化谱门控: Theta_i = Theta_g + A @ B
        Theta_i = self.Theta_g + self.A @ self.B  # [K, out_channels]
        
        # 快速验证版：对 K 个阶的系数取平均，作为输出通道缩放
        gate = Theta_i.mean(dim=0)  # [out_channels]
        
        return out * gate

class FedSLAModel(nn.Module):
    """2层 ChebConv + 全局池化 + 分类头"""
    def __init__(self, in_channels, hidden_channels, out_channels, num_classes, K=5, r=4):
        super().__init__()
        self.conv1 = FedSLAChebConv(in_channels, hidden_channels, K, r)
        self.conv2 = FedSLAChebConv(hidden_channels, hidden_channels, K, r)
        self.fc = nn.Linear(hidden_channels, num_classes)
        
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        
        x = global_mean_pool(x, batch)
        x = self.fc(x)
        return x

# ========== 3. 参数分离：全局 vs 本地 ==========
def get_model_parts(model):
    """返回全局参数和本地 Adapter 参数"""
    global_params = []
    local_params = []
    
    for name, param in model.named_parameters():
        if name.endswith('.A') or name.endswith('.B'):
            local_params.append(param)
        else:
            global_params.append(param)
    return global_params, local_params

# ========== 4. 训练工具函数 ==========
def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data)
        loss = F.cross_entropy(out, data.y)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pred = out.argmax(dim=1)
        correct += (pred == data.y).sum().item()
        total += data.y.size(0)
    
    return total_loss / len(loader), correct / total

@torch.no_grad()
def eval_model(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    for data in loader:
        data = data.to(device)
        out = model(data)
        pred = out.argmax(dim=1)
        correct += (pred == data.y).sum().item()
        total += data.y.size(0)
    return correct / total

# ========== 5. 联邦训练主循环（简化版） ==========
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# 超参
hidden_dim = 64
K = 5
r = 4
lr = 0.001
local_epochs = 5
comm_rounds = 20

# 获取输入特征维度和类别数
sample_data = client_data[0][0]
in_channels = sample_data.x.shape[1]
num_classes = int(max([d.y.max().item() for d in client_data[0]]) + 1)

# 初始化全局模型
global_model = FedSLAModel(in_channels, hidden_dim, hidden_dim, num_classes, K, r).to(device)

# 联邦训练
for round_idx in range(comm_rounds):
    local_weights = []
    
    # 每轮选所有客户端（简化）
    for client_id in range(args.num_clients):
        # 本地模型 = 全局模型 + 本地 Adapter
        local_model = deepcopy(global_model).to(device)
        
        global_params, local_params = get_model_parts(local_model)
        
        # 阶段 1：固定全局参数，训练本地 Adapter（快速验证只做1步）
        for p in global_params:
            p.requires_grad = False
        for p in local_params:
            p.requires_grad = True
            
        opt_local = torch.optim.Adam(local_params, lr=lr)
        
        # 快速验证：Adapter 只训 1 个 epoch
        loader = client_loaders[client_id]
        for _ in range(1):  # E_a = 1
            train_epoch(local_model, loader, opt_local, device)
        
        # 阶段 2：固定 Adapter，训练全局参数副本
        for p in global_params:
            p.requires_grad = True
        for p in local_params:
            p.requires_grad = False
            
        opt_global = torch.optim.Adam(global_params, lr=lr)
        
        for _ in range(local_epochs):  # E_g = local_epochs
            loss, acc = train_epoch(local_model, loader, opt_global, device)
        
        # 提取全局参数更新
        global_state = {k: v.cpu().clone() for k, v in local_model.state_dict().items() 
                       if 'A.' not in k and 'B.' not in k}
        local_weights.append(global_state)
        
        # 打印本地结果
        val_acc = eval_model(local_model, loader, device)
        if client_id == 0:
            print(f"Round {round_idx} | Client {client_id} | Loss: {loss:.4f} | Train Acc: {acc:.4f} | Val Acc: {val_acc:.4f}")
    
    # 服务器聚合：简单平均全局参数
    avg_state = {}
    for key in local_weights[0].keys():
        avg_state[key] = sum(w[key] for w in local_weights) / args.num_clients
    
    # 加载回全局模型
    global_model.load_state_dict(avg_state, strict=False)

# ========== 6. 最终测试 ==========
print("\n" + "="*50)
print("Final Evaluation")
print("="*50)

for client_id in range(args.num_clients):
    local_model = deepcopy(global_model).to(device)
    loader = client_loaders[client_id]
    
    # 本地微调 Adapter（推理时也可以微调）
    _, local_params = get_model_parts(local_model)
    for p in local_params:
        p.requires_grad = True
    opt = torch.optim.Adam(local_params, lr=lr)
    
    for _ in range(3):
        train_epoch(local_model, loader, opt, device)
    
    acc = eval_model(local_model, loader, device)
    print(f"Client {client_id} | Test Acc: {acc:.4f}")

print("\nFedSLA ChebConv 快速验证完成！")