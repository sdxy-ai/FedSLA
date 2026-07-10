import argparse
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


def parse_args():
    parser = argparse.ArgumentParser()

    # basic
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use_cuda", type=int, default=1)
    parser.add_argument("--gpuid", type=int, default=0)
    parser.add_argument("--root", type=str, default="./data")
    parser.add_argument("--result_root", type=str, default="./results")
    parser.add_argument("--exp", type=str, required=True)

    # task and data
    parser.add_argument("--scenario", type=str, default="graph_fl")
    parser.add_argument("--task", type=str, default="graph_cls")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--simulation", type=str, required=True)
    parser.add_argument("--clients", type=int, required=True)
    parser.add_argument("--split", type=str, default="0.6-0.2-0.2")
    parser.add_argument("--train_val_test", type=str, default="0.6-0.2-0.2")
    parser.add_argument("--skew_alpha", type=float, default=0.5)

    # algorithm and model
    parser.add_argument("--algorithm", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)

    # model hyperparameters
    parser.add_argument("--hid_dim", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.5)

    # training
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--client_frac", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--optim", type=str, default="adam")
    parser.add_argument("--local_lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    # FedProx
    parser.add_argument(
        "--fedprox_mu",
        "--mu",
        dest="fedprox_mu",
        type=float,
        default=1e-3,
        help="FedProx proximal coefficient. --mu is kept as an alias.",
    )
    parser.add_argument("--agg_weight", type=str, default="sample", choices=["sample", "uniform"])
    parser.add_argument("--private_input_layer", type=int, default=0)

    # FedSLA
    parser.add_argument("--cheb_k", type=int, default=5)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--adapter_alpha", type=float, default=1.0)
    parser.add_argument("--adapter_reg", type=float, default=1e-4)
    parser.add_argument("--adapter_epochs", type=int, default=1)
    parser.add_argument("--global_epochs", type=int, default=5)
    parser.add_argument("--local_head", type=int, default=0)
    parser.add_argument("--upload_adapter", type=int, default=0)
    parser.add_argument("--safe_adapter", type=int, default=0)
    parser.add_argument(
        "--adapter_scale_candidates",
        type=str,
        default="0,0.1,0.25,0.5,1.0",
    )
    parser.add_argument("--adapter_warmup_rounds", type=int, default=0)
    parser.add_argument(
        "--adapter_gate_metric",
        type=str,
        default="accuracy",
        choices=["accuracy", "macro_f1"],
    )

    # FedSLA-SUPA: Spectral Update-fingerprint Personalized Aggregation
    parser.add_argument("--spectral_update_agg", type=int, default=0)
    parser.add_argument("--supa_beta", type=float, default=0.5)
    parser.add_argument("--supa_tau", type=float, default=0.5)
    parser.add_argument("--supa_start_round", type=int, default=1)
    parser.add_argument("--supa_layers", type=str, default="conv2")
    parser.add_argument(
        "--supa_normalize",
        type=str,
        default="l1",
        choices=["l1", "l2", "none"],
    )
    parser.add_argument("--supa_include_sample_weight", type=int, default=1)

    parser.add_argument("--supa_center_fingerprint", type=int, default=0)
    parser.add_argument("--supa_mask_self", type=int, default=0)
    parser.add_argument("--supa_adaptive_beta", type=int, default=0)
    parser.add_argument("--supa_min_beta", type=float, default=0.0)
    parser.add_argument("--supa_conf_threshold", type=float, default=0.0)
    parser.add_argument("--split_file", type=str, default=None)

    # spectral analysis
    parser.add_argument("--save_spectral", type=int, default=0)
    parser.add_argument("--log_spectral_every", type=int, default=0)
    parser.add_argument("--spectral_layers", type=str, default="conv2")
    parser.add_argument("--spectral_bins", type=int, default=20)
    parser.add_argument("--spectral_reduce", type=str, default="fro")
    parser.add_argument("--spectral_max_graphs", type=int, default=50)

    # FedSSP
    parser.add_argument("--fedssp_heads", type=int, default=4)
    parser.add_argument("--pref_alpha", type=float, default=1.0)
    parser.add_argument("--pgpa_tau", type=float, default=1.0)
    parser.add_argument("--fedssp_share_mode", type=str, default="official")
    parser.add_argument("--fedssp_use_cache", type=int, default=1)
    parser.add_argument("--fedssp_momentum", type=float, default=0.5)
    

    return parser.parse_args()


def main():
    cli = parse_args()

    args = config.args

    # seed
    args.seed = cli.seed
    set_seed(args.seed)

    # device
    args.use_cuda = bool(cli.use_cuda)
    args.gpuid = cli.gpuid

    # basic
    args.root = cli.root
    args.result_root = cli.result_root
    args.exp_name = cli.exp

    # task and data
    args.scenario = cli.scenario
    args.task = cli.task
    args.dataset = [x.strip() for x in cli.dataset.split(",")]
    args.simulation_mode = cli.simulation
    args.num_clients = cli.clients
    args.split = cli.split
    args.train_val_test = cli.train_val_test
    args.skew_alpha = cli.skew_alpha

    # algorithm and model
    args.fl_algorithm = cli.algorithm.lower()
    args.model = [x.strip().lower() for x in cli.model.split(",")]

    # model hyperparameters
    args.hid_dim = cli.hid_dim
    args.num_layers = cli.num_layers
    args.dropout = cli.dropout

    # training
    args.num_rounds = cli.rounds
    args.num_epochs = cli.global_epochs
    args.client_frac = cli.client_frac
    args.sample_rate = cli.client_frac
    args.batch_size = cli.batch_size
    args.optim = cli.optim
    args.local_lr = cli.local_lr
    args.weight_decay = cli.weight_decay
    args.agg_weight = cli.agg_weight
    args.private_input_layer = bool(cli.private_input_layer)

    # FedProx
    args.mu = cli.fedprox_mu
    args.fedprox_mu = cli.fedprox_mu

    # FedSLA
    args.cheb_k = cli.cheb_k
    args.adapter_rank = cli.rank
    args.adapter_alpha = cli.adapter_alpha
    args.adapter_reg = cli.adapter_reg
    args.adapter_epochs = cli.adapter_epochs
    args.global_epochs = cli.global_epochs
    args.local_head = bool(cli.local_head)
    args.upload_adapter = bool(cli.upload_adapter)
    args.fedsla_variant = "spectral_lora"
    args.safe_adapter = bool(cli.safe_adapter)
    args.adapter_scale_candidates = cli.adapter_scale_candidates
    args.adapter_warmup_rounds = cli.adapter_warmup_rounds
    args.adapter_gate_metric = cli.adapter_gate_metric
    args.supa_conf_threshold = cli.supa_conf_threshold

    # FedSLA-SUPA
    args.spectral_update_agg = bool(cli.spectral_update_agg)
    args.supa_beta = cli.supa_beta
    args.supa_tau = cli.supa_tau
    args.supa_start_round = cli.supa_start_round
    args.supa_layers = cli.supa_layers
    args.supa_normalize = cli.supa_normalize
    args.supa_include_sample_weight = bool(cli.supa_include_sample_weight)
    args.supa_center_fingerprint = bool(cli.supa_center_fingerprint)
    args.supa_mask_self = bool(cli.supa_mask_self)
    args.supa_adaptive_beta = bool(cli.supa_adaptive_beta)
    args.supa_min_beta = cli.supa_min_beta
    args.split_file = cli.split_file

    # FedSSP
    args.fedssp_heads = cli.fedssp_heads
    args.pref_alpha = cli.pref_alpha
    args.pgpa_tau = cli.pgpa_tau
    args.fedssp_share_mode = cli.fedssp_share_mode
    args.fedssp_use_cache = bool(cli.fedssp_use_cache)
    args.fedssp_momentum = cli.fedssp_momentum

    # metrics and saving
    args.metrics = ["accuracy", "macro_f1"]
    args.evaluation_mode = "local_model_on_local_data"
    args.save_metrics_csv = True
    args.save_client_metrics = True

    # spectral analysis
    args.save_spectral = bool(cli.save_spectral)
    args.log_spectral_every = cli.log_spectral_every
    args.spectral_layers = None if cli.spectral_layers.lower() == "none" else cli.spectral_layers
    args.spectral_bins = cli.spectral_bins
    args.spectral_reduce = cli.spectral_reduce
    args.spectral_max_graphs = cli.spectral_max_graphs

    print("=" * 80)
    print("Experiment configuration")
    print("=" * 80)
    print(f"exp_name          : {args.exp_name}")
    print(f"seed              : {args.seed}")
    print(f"algorithm         : {args.fl_algorithm}")
    print(f"model             : {args.model}")
    print(f"dataset           : {args.dataset}")
    print(f"split_file        : {args.split_file}")
    print(f"simulation        : {args.simulation_mode}")
    print(f"num_clients       : {args.num_clients}")
    print(f"num_rounds        : {args.num_rounds}")
    print(f"hid_dim           : {args.hid_dim}")
    print(f"num_layers        : {args.num_layers}")
    print(f"dropout           : {args.dropout}")
    print(f"local_lr          : {args.local_lr}")
    print(f"batch_size        : {args.batch_size}")
    print(f"cheb_k            : {args.cheb_k}")
    print(f"adapter_rank      : {args.adapter_rank}")
    print(f"adapter_alpha     : {args.adapter_alpha}")
    print(f"adapter_reg       : {args.adapter_reg}")
    print(f"fedprox_mu        : {args.fedprox_mu}")
    print(f"global_epochs     : {args.global_epochs}")
    print(f"adapter_epochs    : {args.adapter_epochs}")
    print(f"agg_weight        : {args.agg_weight}")
    print(f"fedssp_heads      : {args.fedssp_heads}")
    print(f"pgpa_tau          : {args.pgpa_tau}")
    print(f"fedssp_share_mode : {args.fedssp_share_mode}")
    print(f"save_spectral     : {args.save_spectral}")
    print(f"spectral_reduce   : {args.spectral_reduce}")
    print(f"fedssp_momentum   : {args.fedssp_momentum}")
    print(f"safe_adapter      : {args.safe_adapter}")
    print(f"adapter_scale_candidates : {args.adapter_scale_candidates}")
    print(f"adapter_warmup_rounds : {args.adapter_warmup_rounds}")
    print(f"adapter_gate_metric : {args.adapter_gate_metric}")
    print(f"spectral_update_agg : {args.spectral_update_agg}")
    print(f"supa_beta : {args.supa_beta}")
    print(f"supa_tau : {args.supa_tau}")
    print(f"supa_start_round : {args.supa_start_round}")
    print(f"supa_layers : {args.supa_layers}")
    print(f"supa_normalize : {args.supa_normalize}")
    print(f"supa_include_sample_weight : {args.supa_include_sample_weight}")
    print(f"supa_center_fingerprint : {args.supa_center_fingerprint}")
    print(f"supa_mask_self : {args.supa_mask_self}")
    print(f"supa_adaptive_beta : {args.supa_adaptive_beta}")
    print(f"supa_min_beta : {args.supa_min_beta}")
    print(f"supa_conf_threshold : {args.supa_conf_threshold}")
    print("=" * 80)


    trainer = FGLTrainer(args)
    trainer.train()


if __name__ == "__main__":
    main()