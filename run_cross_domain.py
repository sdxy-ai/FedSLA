import openfgl.config as config
from openfgl.flcore.trainer import FGLTrainer

args = config.args

# ========== 跨域配置（核心实验） ==========
args.root = "./data"
args.scenario = "graph_fl"
args.dataset = ["BZR", "PROTEINS", "NCI1"]   # 每个客户端一个完整数据集
args.simulation_mode = "graph_fl_cross_domain"
args.task = "graph_cls"
args.num_clients = 3                          # 必须等于数据集个数
args.split = "0.6-0.2-0.2"
args.train_val_test = "0.6-0.2-0.2"

# ========== FedSLA 模型 & 算法 ==========
args.model = ["fedsla_cheb"]
args.fl_algorithm = "fedsla"
args.hid_dim = 64
args.num_layers = 2
args.dropout = 0.5

# ========== FedSLA 超参 ==========
args.cheb_k = 5
args.adapter_rank = 4
args.adapter_epochs = 3        # 跨域时 Adapter 多训几轮
args.global_epochs = 3
args.local_lr = 0.001

# ========== 联邦训练 ==========
args.num_rounds = 20
args.batch_size = 32
args.sample_rate = 1.0
args.metrics = ["accuracy"]
args.seed = 42
args.device = "cuda"

print("="*60)
print("FedSLA Cross-Domain Experiment")
print(f"Datasets: {args.dataset}")
print(f"Clients: {args.num_clients}")
print("="*60)

trainer = FGLTrainer(args)
trainer.train()