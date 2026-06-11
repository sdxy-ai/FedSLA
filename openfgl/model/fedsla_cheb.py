import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import ChebConv, global_mean_pool


class FedSLAChebConv(nn.Module):
    """
    ChebConv + 全局谱门控 Theta_g + 低秩 Adapter (A, B)
    """
    def __init__(self, in_channels, out_channels, K=5, r=4):
        super().__init__()
        self.K = K
        self.out_channels = out_channels
        
        # 基础 ChebConv
        self.cheb = ChebConv(in_channels, out_channels, K)
        
        # 全局谱门控
        self.Theta_g = nn.Parameter(torch.ones(K, out_channels))
        
        # 低秩 Adapter
        self.A = nn.Parameter(torch.randn(K, r) * 0.01)
        self.B = nn.Parameter(torch.randn(r, out_channels) * 0.01)
        
    def forward(self, x, edge_index, edge_weight=None):
        out = self.cheb(x, edge_index, edge_weight)  # [N, out_channels]
        
        # 个性化谱门控
        Theta_i = self.Theta_g + self.A @ self.B  # [K, out_channels]
        gate = Theta_i.mean(dim=0)  # [out_channels]
        
        return out * gate


class FedSLAGNN(nn.Module):
    """
    适配 OpenFGL 的图分类模型。
    forward 必须返回 (embedding, logits)
    """
    def __init__(self, in_channels, hidden_channels, num_classes, K=5, r=4, dropout=0.5):
        super().__init__()
        self.conv1 = FedSLAChebConv(in_channels, hidden_channels, K, r)
        self.conv2 = FedSLAChebConv(hidden_channels, hidden_channels, K, r)
        self.fc = nn.Linear(hidden_channels, num_classes)
        self.dropout = dropout
        
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        
        # 图级表示 (embedding)
        embedding = global_mean_pool(x, batch)
        
        # 分类 logits
        logits = self.fc(embedding)
        
        return embedding, logits
    
    def global_state_dict(self):
        """
        只返回全局参数：
        - 过滤掉本地 Adapter (A/B)
        - 过滤掉输入层 conv1（跨域时各客户端特征维度不同，无法聚合）
        """
        return {k: v for k, v in self.state_dict().items() 
                if not (k.startswith('conv1.') or k.endswith('.A') or k.endswith('.B'))}
    
    def load_global_state_dict(self, state_dict):
        """
        只加载全局参数：不覆盖本地 conv1 和 Adapter
        """
        global_dict = {k: v for k, v in state_dict.items() 
                    if not (k.startswith('conv1.') or k.endswith('.A') or k.endswith('.B'))}
        self.load_state_dict(global_dict, strict=False)