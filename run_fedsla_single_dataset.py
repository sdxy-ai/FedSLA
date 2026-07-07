import openfgl.config as config
from openfgl.flcore.trainer import FGLTrainer

args = config.args

# ========== Data ==========
args.root = "./data"
args.scenario = "graph_fl"
args.dataset = ["PROTEINS"]
args.simulation_mode = "graph_fl_label_skew"
args.task = "graph_cls"
args.num_clients = 5
args.client_frac = 1.0
args.split = "0.6-0.2-0.2"
args.train_val_test = "0.6-0.2-0.2"

# ========== Model / Algorithm ==========
args.model = ["fedsla_cheb"]
args.fl_algorithm = "fedsla"
args.hid_dim = 64
args.num_layers = 2
args.dropout = 0.5

# ========== FedSLA ==========
args.cheb_k = 5
args.adapter_rank = 4
args.adapter_alpha = 1.0
args.adapter_epochs = 1
args.global_epochs = 5
args.lambda_spec = 1e-4
args.private_input_layer = False

# ========== Training ==========
args.num_rounds = 50
args.client_frac = 1.0
args.batch_size = 32
args.lr = 0.001
args.local_lr = 0.001
args.weight_decay = 0.0

args.use_cuda = True
args.gpuid = 0
args.seed = 42
args.debug = False
args.skew_alpha = 0.5
args.metrics = ["accuracy"]
args.eval_train = True
args.eval_val = True
args.eval_test = True

trainer = FGLTrainer(args)
trainer.train()
