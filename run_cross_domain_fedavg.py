import openfgl.config as config
from openfgl.flcore.trainer import FGLTrainer

args = config.args

# ========== 数据配置（与 FedSLA 完全一致） ==========
args.root = "./data"
args.scenario = "graph_fl"
args.dataset = ["BZR", "PROTEINS", "NCI1"]
args.simulation_mode = "graph_fl_cross_domain"
args.task = "graph_cls"
args.num_clients = 3
args.split = "0.6-0.2-0.2"
args.train_val_test = "0.6-0.2-0.2"

# ========== FedAvg 模型 & 算法 ==========
args.model = ["gin"]           # 标准 GNN 基线
args.fl_algorithm = "fedavg"
args.hid_dim = 64
args.num_layers = 2
args.dropout = 0.5

# ========== 本地训练（公平对比：≈ adapter_epochs + global_epochs） ==========
args.num_epochs = 6            # FedAvg 本地训练 6 个 epoch
args.batch_size = 32
args.local_lr = 0.001

# ========== 联邦训练 ==========
args.num_rounds = 20
args.sample_rate = 1.0
args.metrics = ["accuracy"]
args.seed = 42
args.device = "cuda"

print("="*60)
print("FedAvg Cross-Domain Experiment")
print(f"Datasets: {args.dataset}")
print(f"Clients: {args.num_clients}")
print("="*60)

trainer = FGLTrainer(args)
trainer.train()