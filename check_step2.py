import openfgl.config as config
from openfgl.flcore.trainer import FGLTrainer

args = config.args
args.root = "./data"
args.scenario = "graph_fl"
args.dataset = ["PROTEINS"]
args.simulation_mode = "graph_fl_label_skew"
args.task = "graph_cls"
args.num_clients = 5
args.fl_algorithm = "fedavg"
args.model = ["gin"]
args.metrics = ["accuracy"]

# 关键：补上缺失的 skew_alpha
args.skew_alpha = 0.5  # Dirichlet 分布参数，越小标签越偏斜

trainer = FGLTrainer(args)
trainer.train()