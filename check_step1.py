import openfgl.config as config
from openfgl.flcore.trainer import FGLTrainer

# 基础配置
args = config.args
args.root = "./data"                    # 数据下载目录
args.dataset = ["Cora"]                 # 数据集
args.simulation_mode = "subgraph_fl_louvain"  # 子图划分策略
args.num_clients = 10
args.fl_algorithm = "fedavg"            # 联邦算法
args.model = ["gcn"]                    # 骨干网络
args.metrics = ["accuracy"]             # 评价指标

# 运行
trainer = FGLTrainer(args)
trainer.train()