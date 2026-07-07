import random
import numpy as np
import torch

import openfgl.config as config
from openfgl.flcore.trainer import FGLTrainer


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


args = config.args

# ============================================================
# 0. 随机种子与设备
# ============================================================
args.seed = 0
set_seed(args.seed)

args.use_cuda = True
args.gpuid = 0

# ============================================================
# 1. 数据与联邦场景配置
# ============================================================
args.root = "./data"

# Graph-FL 图分类任务
args.scenario = "graph_fl"
args.task = "graph_cls"

# 单数据集 label-skew 测试
args.dataset = ["PROTEINS"]
args.simulation_mode = "graph_fl_label_skew"

# 客户端数量
args.num_clients = 5

# label-skew 强度
# 越小异构越强，常用 0.1 / 0.5 / 1.0
args.skew_alpha = 0.5

# 数据划分比例
args.split = "0.6-0.2-0.2"
args.train_val_test = "0.6-0.2-0.2"

# ============================================================
# 2. 模型与算法配置
# ============================================================
args.fl_algorithm = "fedsla"
args.model = ["fedsla_cheb"]

# 模型结构
args.hid_dim = 64
args.num_layers = 2
args.dropout = 0.5

# FedSLA 谱卷积参数
args.cheb_k = 5
args.adapter_rank = 4
args.adapter_alpha = 1.0
args.adapter_reg = 1e-4

# 是否使用本地分类头
# 主实验建议 False，消融时再设 True
args.local_head = False

# 是否上传 Adapter
# FedSLA 主方法必须 False
# 消融实验可以设 True
args.upload_adapter = False

# FedSLA 变体标记，方便结果目录命名
args.fedsla_variant = "spectral_lora"

# ============================================================
# 3. 本地训练配置
# ============================================================
args.optim = "adam"
args.local_lr = 0.001
args.weight_decay = 5e-4

# FedSLA 两阶段本地训练：
# 先训练 Adapter，再训练全局参数
args.adapter_epochs = 1
args.global_epochs = 5

args.batch_size = 32

# ============================================================
# 4. 联邦训练配置
# ============================================================
# 先做 2 轮冒烟测试
# 确认无报错后再改成 20 / 50 / 100 / 200
args.num_rounds = 100

# 每轮参与客户端比例
# 正式实验建议 1.0，保证所有客户端参与，结果更稳定
args.client_frac = 1.0

# 有些旧脚本可能使用 sample_rate，但 trainer 实际用 client_frac
# 这里保留，避免其他模块引用时报错
args.sample_rate = 1.0

# ============================================================
# 5. 评估指标与评估模式
# ============================================================
args.metrics = ["accuracy", "macro_f1"]

# 个性化方法推荐使用本地模型在本地数据上评估
args.evaluation_mode = "local_model_on_local_data"

# ============================================================
# 6. 结果保存配置
# ============================================================
args.result_root = "./results"
args.exp_name = "fedsla_proteins_label_skew_20r"

# 保存每轮整体指标
args.save_metrics_csv = True

# 保存每轮每个客户端指标
args.save_client_metrics = True

# ============================================================
# 7. 谱响应失配分析配置
# ============================================================
# 第一次冒烟测试建议先关闭谱分析
# 训练流程确认无误后，再打开
args.save_spectral = True
args.log_spectral_every = 10

# 如果要开启谱分析，改成：
# args.save_spectral = True
# args.log_spectral_every = 1
# args.spectral_layers = "conv2"
# args.spectral_bins = 20
# args.spectral_reduce = "mean"
# args.spectral_max_graphs = 30

args.spectral_layers = "conv2"
args.spectral_bins = 20
args.spectral_reduce = "fro"
args.spectral_max_graphs = 50

# ============================================================
# 8. 打印当前实验配置
# ============================================================
print("=" * 80)
print("FedSLA smoke test configuration")
print("=" * 80)
print(f"algorithm          : {args.fl_algorithm}")
print(f"model              : {args.model}")
print(f"dataset            : {args.dataset}")
print(f"simulation_mode    : {args.simulation_mode}")
print(f"num_clients        : {args.num_clients}")
print(f"num_rounds         : {args.num_rounds}")
print(f"client_frac        : {args.client_frac}")
print(f"cheb_k             : {args.cheb_k}")
print(f"adapter_rank       : {args.adapter_rank}")
print(f"adapter_alpha      : {args.adapter_alpha}")
print(f"adapter_reg        : {args.adapter_reg}")
print(f"adapter_epochs     : {args.adapter_epochs}")
print(f"global_epochs      : {args.global_epochs}")
print(f"metrics            : {args.metrics}")
print(f"evaluation_mode    : {args.evaluation_mode}")
print(f"save_metrics_csv   : {args.save_metrics_csv}")
print(f"save_client_metrics: {args.save_client_metrics}")
print(f"save_spectral      : {args.save_spectral}")
print(f"result_root        : {args.result_root}")
print(f"exp_name           : {args.exp_name}")
print("=" * 80)

# ============================================================
# 9. 启动训练
# ============================================================
if __name__ == "__main__":
    trainer = FGLTrainer(args)
    trainer.train()