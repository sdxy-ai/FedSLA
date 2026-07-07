import openfgl.config as config
from openfgl.flcore.trainer import FGLTrainer

args = config.args

# ========== 数据配置 ==========
args.root = "./data"
args.scenario = "graph_fl"
args.task = "graph_cls"

# 单数据集：这里要和你的 run_fedsla_single_dataset.py 保持一致
args.dataset = ["PROTEINS"]

args.simulation_mode = "graph_fl_label_skew"
args.num_clients = 5
args.client_frac = 1.0
args.skew_alpha = 0.5

args.split = "0.6-0.2-0.2"
args.train_val_test = "0.6-0.2-0.2"

# ========== 模型与算法 ==========
args.model = ["gin"]
args.fl_algorithm = "isolate"

args.hid_dim = 64
args.num_layers = 2
args.dropout = 0.5

# ========== 本地训练配置 ==========
# 为了和 FedSLA 公平，FedSLA 是 global_epochs + adapter_epochs = 5 + 1 = 6
args.num_epochs = 6
args.batch_size = 32
args.lr = 0.001
args.local_lr = 0.001
args.weight_decay = 0.0

# ========== 联邦训练配置 ==========
args.num_rounds = 50

# ========== 评估配置 ==========
args.metrics = ["accuracy"]

# ========== 设备与随机种子 ==========
args.use_cuda = True
args.gpuid = 0
args.seed = 42

trainer = FGLTrainer(args)
trainer.train()