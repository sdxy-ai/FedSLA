import openfgl.config as config
from openfgl.flcore.trainer import FGLTrainer

algorithms = ["isolate", "fedavg", "fedprox"]

for alg in algorithms:
    print(f"\n{'='*40}")
    print(f"Running: {alg}")
    print(f"{'='*40}")
    
    args = config.args
    args.root = "./data"
    args.scenario = "graph_fl"
    args.dataset = ["PROTEINS"]
    args.simulation_mode = "graph_fl_label_skew"
    args.task = "graph_cls"
    args.num_clients = 5
    args.fl_algorithm = alg
    args.model = ["gin"]
    args.metrics = ["accuracy"]
    
    # 补上缺失的 skew_alpha
    args.skew_alpha = 0.5
    
    trainer = FGLTrainer(args)
    trainer.train()