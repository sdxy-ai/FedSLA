import openfgl.config as config
from openfgl.flcore.trainer import FGLTrainer
import os

# 统一数据配置（与跨域实验一致）
DATA_CFG = {
    "root": "./data",
    "scenario": "graph_fl",
    "dataset": ["BZR", "PROTEINS", "NCI1"],
    "simulation_mode": "graph_fl_cross_domain",
    "task": "graph_cls",
    "num_clients": 3,
    "split": "0.6-0.2-0.2",
    "train_val_test": "0.6-0.2-0.2",
    "batch_size": 32,
    "num_rounds": 20,
    "sample_rate": 1.0,
    "metrics": ["accuracy"],
    "seed": 42,
    "device": "cuda",
    "hid_dim": 64,
    "num_layers": 2,
    "dropout": 0.5,
    "local_lr": 0.001,
}

# 各方法配置
EXPS = [
    {
        "name": "FedAvg",
        "fl_algorithm": "fedavg",
        "model": ["gin"],
        "num_epochs": 5,
    },
    {
        "name": "FedProx",
        "fl_algorithm": "fedprox",
        "model": ["gin"],
        "num_epochs": 5,
        "mu": 0.01,              # FedProx 近端项系数
    },
    {
        "name": "FedSLA",
        "fl_algorithm": "fedsla",
        "model": ["fedsla_cheb"],
        "num_epochs": 5,         # OpenFGL 内部用，FedSLA 实际用 adapter_epochs/global_epochs
        "adapter_epochs": 3,
        "global_epochs": 3,
        "cheb_k": 5,
        "adapter_rank": 4,
    },
]

os.makedirs("./logs", exist_ok=True)

for exp in EXPS:
    print(f"\n{'='*60}")
    print(f">>> Running {exp['name']}")
    print(f"{'='*60}")
    
    args = config.args
    
    # 加载统一配置
    for k, v in DATA_CFG.items():
        setattr(args, k, v)
    
    # 加载方法配置
    for k, v in exp.items():
        if k != "name":
            setattr(args, k, v)
    
    # 运行
    trainer = FGLTrainer(args)
    trainer.train()
    
    # 提示用户从终端日志提取 best_test_accuracy
    print(f"<<< {exp['name']} finished. Extract best_test_accuracy from log above.")

print("\nAll baselines finished! Compare 'best_test_accuracy' lines.")