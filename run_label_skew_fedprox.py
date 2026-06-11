import openfgl.config as config
from openfgl.flcore.trainer import FGLTrainer

args = config.args

# 数据配置与 FedAvg 相同
args.root = "./data"
args.scenario = "graph_fl"
args.dataset = ["PROTEINS"]
args.simulation_mode = "graph_fl_label_skew"
args.skew_alpha = 0.5
args.split = "0.6-0.2-0.2"
args.train_val_test = "0.6-0.2-0.2"
args.task = "graph_cls"
args.num_clients = 5

# FedProx
args.model = ["gin"]
args.fl_algorithm = "fedprox"
args.hid_dim = 64
args.num_layers = 2
args.dropout = 0.5
args.mu = 0.01              # 近端项系数
args.num_epochs = 6
args.batch_size = 32
args.local_lr = 0.001

args.num_rounds = 20
args.sample_rate = 1.0
args.metrics = ["accuracy"]
args.seed = 42
args.device = "cuda"

print("="*60)
print("FedProx Label-Skew Experiment")
print("="*60)

trainer = FGLTrainer(args)
trainer.train()