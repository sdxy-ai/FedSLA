import openfgl.config as config
from openfgl.flcore.trainer import FGLTrainer

args = config.args

# === 数据 ===
args.root = "./data"
args.scenario = "graph_fl"
args.dataset = ["PROTEINS"]
args.simulation_mode = "graph_fl_label_skew"
args.skew_alpha = 0.5
args.split = "0.6-0.2-0.2"
args.task = "graph_cls"
args.num_clients = 5

# === 模型 & 算法 ===
args.model = ["fedsla_cheb"]
args.fl_algorithm = "fedsla"

# === FedSLA 超参 ===
args.cheb_k = 5
args.adapter_rank = 4
args.adapter_epochs = 1
args.global_epochs = 5
args.local_lr = 0.001
args.hid_dim = 64          # 改这里：OpenFGL 用 hid_dim
args.num_layers = 2        # 加这行：兼容 OpenFGL 其他模型
args.dropout = 0.5

# === OpenFGL 通用训练参数（GraphClsTask.train() 需要）===
args.num_epochs = 5          # 本地 epoch 数
args.batch_size = 32
args.train_val_test = "0.6-0.2-0.2"
args.metrics = ["accuracy"]
args.seed = 42
args.device = "cuda"

# === 联邦配置 ===
args.num_rounds = 20
args.sample_rate = 1.0       # 每轮采样比例，1.0 表示全选

# 启动
trainer = FGLTrainer(args)
trainer.train()