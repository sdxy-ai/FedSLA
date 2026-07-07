import os
import openfgl.config as config
from openfgl.flcore.trainer import FGLTrainer

args = config.args


def getenv_str(name, default):
    return os.environ.get(name, default)


def getenv_int(name, default):
    return int(os.environ.get(name, default))


def getenv_float(name, default):
    return float(os.environ.get(name, default))


# ========== 从环境变量读取实验设置 ==========
SETTING = getenv_str("SETTING", "single")          # single / cross
METHOD = getenv_str("METHOD", "fedsla")            # local / fedavg / fedprox / fedsla / spatial_lora / full_spectral
SEED = getenv_int("SEED", 42)

CHEB_K = getenv_int("CHEB_K", 5)
ADAPTER_RANK = getenv_int("ADAPTER_RANK", 4)
ADAPTER_ALPHA = getenv_float("ADAPTER_ALPHA", 1.0)
LAMBDA_SPEC = getenv_float("LAMBDA_SPEC", 1e-4)

NUM_ROUNDS = getenv_int("NUM_ROUNDS", 50)


# ========== 数据配置 ==========
args.root = "./data"
args.scenario = "graph_fl"
args.task = "graph_cls"

if SETTING == "single":
    # 必须和你现有 FedSLA single 设置保持一致
    args.dataset = ["PROTEINS"]
    args.simulation_mode = "graph_fl_label_skew"
    args.num_clients = 5
    args.private_input_layer = False

elif SETTING == "cross":
    args.dataset = ["BZR", "PROTEINS", "NCI1"]
    args.simulation_mode = "graph_fl_cross_domain"
    args.num_clients = 3
    args.private_input_layer = True

else:
    raise ValueError(f"Unsupported SETTING: {SETTING}")

args.client_frac = 1.0
args.skew_alpha = 0.5
args.split = "0.6-0.2-0.2"
args.train_val_test = "0.6-0.2-0.2"


# ========== 方法配置 ==========
if METHOD == "local":
    args.model = ["gin"]
    args.fl_algorithm = "isolate"

elif METHOD == "fedavg":
    args.model = ["gin"]
    args.fl_algorithm = "fedavg"

elif METHOD == "fedprox":
    args.model = ["gin"]
    args.fl_algorithm = "fedprox"
    args.fedprox_mu = 1e-3
    args.mu = 1e-3

elif METHOD == "fedsla":
    args.model = ["fedsla_cheb"]
    args.fl_algorithm = "fedsla"

elif METHOD == "spatial_lora":
    args.model = ["spatial_lora_gin"]
    args.fl_algorithm = "fedsla"

elif METHOD == "full_spectral":
    args.model = ["full_spectral_cheb"]
    args.fl_algorithm = "fedsla"

else:
    raise ValueError(f"Unsupported METHOD: {METHOD}")


# ========== 模型参数 ==========
args.hid_dim = 64
args.num_layers = 2
args.dropout = 0.5

# ========== FedSLA / Adapter 参数 ==========
args.cheb_k = CHEB_K
args.adapter_rank = ADAPTER_RANK
args.adapter_alpha = ADAPTER_ALPHA
args.adapter_epochs = 1
args.global_epochs = 5
args.lambda_spec = LAMBDA_SPEC

# ========== 训练参数 ==========
args.num_rounds = NUM_ROUNDS
args.num_epochs = 6
args.batch_size = 32
args.lr = 0.001
args.local_lr = 0.001
args.weight_decay = 0.0

# ========== 评估参数 ==========
args.metrics = ["accuracy"]

# ========== 设备与随机种子 ==========
args.use_cuda = True
args.gpuid = 0
args.seed = SEED

print("=" * 80)
print(f"SETTING={SETTING}")
print(f"METHOD={METHOD}")
print(f"SEED={SEED}")
print(f"DATASET={args.dataset}")
print(f"MODEL={args.model}")
print(f"FL_ALGORITHM={args.fl_algorithm}")
print(f"CHEB_K={args.cheb_k}")
print(f"ADAPTER_RANK={args.adapter_rank}")
print(f"LAMBDA_SPEC={args.lambda_spec}")
print(f"PRIVATE_INPUT_LAYER={args.private_input_layer}")
print("=" * 80)

trainer = FGLTrainer(args)
trainer.train()