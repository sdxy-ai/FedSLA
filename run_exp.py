import os
import argparse
import random

import numpy as np
import torch

import openfgl.config as config
from openfgl.flcore.trainer import FGLTrainer


def configure_reproducibility(seed: int) -> None:
    seed = int(seed)

    # Python哈希随机性必须在启动Python前设置才完全有效；
    # 这里保留仅用于记录当前期望值。
    os.environ.setdefault(
        "PYTHONHASHSEED",
        str(seed),
    )

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    torch.use_deterministic_algorithms(
        True,
        warn_only=False,
    )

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

    # Basic
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use_cuda", type=int, default=1)
    parser.add_argument("--gpuid", type=int, default=0)
    parser.add_argument("--root", type=str, default="./data")
    parser.add_argument(
        "--result_root",
        type=str,
        default="./results",
    )
    parser.add_argument("--exp", type=str, required=True)

    # Task and data
    parser.add_argument(
        "--scenario",
        type=str,
        default="graph_fl",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="graph_cls",
    )
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument(
        "--simulation",
        type=str,
        required=True,
    )
    parser.add_argument("--clients", type=int, required=True)
    parser.add_argument(
        "--split",
        type=str,
        default="0.6-0.2-0.2",
    )
    parser.add_argument(
        "--train_val_test",
        type=str,
        default="0.6-0.2-0.2",
    )
    parser.add_argument("--skew_alpha", type=float, default=0.5)
    parser.add_argument("--split_file", type=str, default=None)

    # Fast graph-classification input pipeline
    parser.add_argument(
        "--graph_data_on_cpu",
        type=int,
        default=1,
        help=(
            "Keep the graph dataset on CPU and move complete "
            "batches to the target device."
        ),
    )
    parser.add_argument(
        "--cache_graph_batches",
        type=int,
        default=1,
        help=(
            "Pre-collate graph batches once and cache them on "
            "the target device."
        ),
    )

    # Algorithm and model
    parser.add_argument("--algorithm", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)

    # Model hyperparameters
    parser.add_argument("--hid_dim", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.5)

    # Training
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--client_frac", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--optim", type=str, default="adam")
    parser.add_argument("--local_lr", type=float, default=0.001)
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=5e-4,
    )

    # FedProx
    parser.add_argument(
        "--fedprox_mu",
        "--mu",
        dest="fedprox_mu",
        type=float,
        default=1e-3,
        help=(
            "FedProx proximal coefficient. "
            "--mu is kept as an alias."
        ),
    )
    parser.add_argument(
        "--agg_weight",
        type=str,
        default="sample",
        choices=["sample", "uniform"],
    )
    parser.add_argument(
        "--private_input_layer",
        type=int,
        default=0,
    )

    # FedSLA
    parser.add_argument("--cheb_k", type=int, default=5)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument(
        "--adapter_alpha",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--adapter_reg",
        type=float,
        default=1e-4,
    )
    parser.add_argument(
        "--adapter_epochs",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--global_epochs",
        type=int,
        default=5,
    )
    parser.add_argument("--local_head", type=int, default=0)
    parser.add_argument("--upload_adapter", type=int, default=0)
    parser.add_argument("--safe_adapter", type=int, default=0)
    parser.add_argument(
        "--adapter_scale_candidates",
        type=str,
        default="0,0.1,0.25,0.5,1.0",
    )
    parser.add_argument(
        "--adapter_warmup_rounds",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--adapter_gate_metric",
        type=str,
        default="accuracy",
        choices=["accuracy", "macro_f1"],
    )

    # GCFL+
    parser.add_argument(
        "--gcfl_eps1",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--gcfl_eps2",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--gcfl_seq_length",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--gcfl_standardize",
        type=int,
        default=0,
    )

    # FedStar
    parser.add_argument(
        "--fedstar_n_rw",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--fedstar_n_dg",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--fedstar_type_init",
        type=str,
        default="rw_dg",
        choices=["rw", "dg", "rw_dg"],
    )



    # FedSLA-SUPA
    parser.add_argument(
        "--spectral_update_agg",
        type=int,
        default=0,
    )
    parser.add_argument("--supa_beta", type=float, default=0.5)
    parser.add_argument("--supa_tau", type=float, default=0.5)
    parser.add_argument(
        "--supa_start_round",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--supa_layers",
        type=str,
        default="conv2",
    )
    parser.add_argument(
        "--supa_normalize",
        type=str,
        default="l1",
        choices=["l1", "l2", "none"],
    )
    parser.add_argument(
        "--supa_include_sample_weight",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--supa_center_fingerprint",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--supa_mask_self",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--supa_adaptive_beta",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--supa_min_beta",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--supa_conf_threshold",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--supa_blend_scope",
        type=str,
        default="all",
        choices=[
            "all",
            "spectral",
        ],
        help=(
            "all preserves strict-v2; "
            "spectral personalizes only "
            "conv2.Theta_g."
        ),
    )



    parser.add_argument(
        "--supa_route_mode",
        type=str,
        default="single",
        choices=[
            "single",
            "bsr",
            "bsr_uniform_peer",
            "bscr",
        ],
    )

    parser.add_argument(
        "--supa_anchor_mode",
        type=str,
        default="prev_avg",
        choices=["prev_avg", "sent"],
    )

    parser.add_argument(
        "--bsr_grid_size",
        type=int,
        default=21,
    )

    parser.add_argument(
        "--bsr_band_edges",
        type=str,
        default="0,0.6666667,1.3333333,2",
    )

    parser.add_argument(
        "--bsr_similarity",
        type=str,
        default="hybrid",
        choices=["energy", "direction", "hybrid"],
    )

    parser.add_argument(
        "--bsr_direction_weight",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--bsr_energy_tau",
        type=float,
        default=0.25,
    )

    parser.add_argument(
        "--bsr_recon_ridge",
        type=float,
        default=0.001,
    )

    parser.add_argument(
        "--bsr_band_gate",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--bsr_classifier_route",
        type=str,
        default="energy_weighted",
        choices=["global", "mean", "energy_weighted"],
    )    
    parser.add_argument(
        "--bscr_ema_mu",
        type=float,
        default=0.9,
    )
    parser.add_argument(
        "--bscr_peer_k",
        type=int,
        default=-1,
        help="-1 means ceil(sqrt(num_clients)).",
    )
    parser.add_argument(
        "--bscr_mutual_topk",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--bscr_lambda_max",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--bscr_lambda_floor",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--bscr_stability_threshold",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--bscr_alpha_min",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--bscr_alpha_max",
        type=float,
        default=0.9,
    )
    parser.add_argument(
        "--bscr_agreement_gate",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--bscr_agreement_mode",
        type=str,
        default="legacy",
        choices=[
            "legacy",
            "hard",
            "soft",
            "off",
        ],
    )
    parser.add_argument(
        "--bscr_agreement_margin",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--bscr_agreement_temperature",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--bscr_strength_mode",
        type=str,
        default="coupled",
        choices=[
            "coupled",
            "decoupled_peer",
        ],
    )
    parser.add_argument(
        "--bscr_peer_lambda_max",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--bscr_peer_conf_threshold",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--bscr_warmup_rounds",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--bscr_classifier_route",
        type=str,
        default="global",
        choices=["global", "mean", "energy_weighted"],
    )

    # Spectral analysis
    parser.add_argument("--save_spectral", type=int, default=0)
    parser.add_argument(
        "--log_spectral_every",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--spectral_layers",
        type=str,
        default="conv2",
    )
    parser.add_argument(
        "--spectral_bins",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--spectral_reduce",
        type=str,
        default="fro",
    )
    parser.add_argument(
        "--spectral_max_graphs",
        type=int,
        default=50,
    )

    # FedSSP
    parser.add_argument("--fedssp_heads", type=int, default=4)
    parser.add_argument("--pref_alpha", type=float, default=1.0)
    parser.add_argument("--pgpa_tau", type=float, default=1.0)
    parser.add_argument(
        "--fedssp_share_mode",
        type=str,
        default="official",
    )
    parser.add_argument(
        "--fedssp_use_cache",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--fedssp_momentum",
        type=float,
        default=0.5,
    )

    # FedSLA-HyTG v1
    parser.add_argument(
        "--hytg_mode",
        type=str,
        default="cluster_adapter",
        choices=[
            "cluster_only",
            "cluster_adapter",
        ],
    )
    parser.add_argument(
        "--hytg_seq_length",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--hytg_split_start",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--hytg_split_dispersion",
        type=float,
        default=0.35,
    )
    parser.add_argument(
        "--hytg_min_cluster_size",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--hytg_max_clusters",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--hytg_standardize",
        type=int,
        default=0,
        choices=[0, 1],
    )
    parser.add_argument(
        "--hytg_signature_layer",
        type=str,
        default="conv2",
    )
    parser.add_argument(
        "--hytg_common_init",
        type=int,
        default=1,
        choices=[0, 1],
    )

    # FedSLA-HyTG validation-utility routing
    parser.add_argument(
        "--hytg_utility_enabled",
        type=int,
        default=1,
        choices=[0, 1],
    )
    parser.add_argument(
        "--hytg_utility_metric",
        type=str,
        default="macro_f1",
        choices=[
            "accuracy",
            "macro_f1",
        ],
    )
    parser.add_argument(
        "--hytg_utility_candidates",
        type=str,
        default="0,0.25,0.5,0.75,1",
    )
    parser.add_argument(
        "--hytg_utility_margin",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--hytg_utility_loss_margin",
        type=float,
        default=1e-4,
    )

    # HyTG-SP-GIN: parameter-free spectral probe
    parser.add_argument(
        "--sp_k",
        type=int,
        default=7,
    )
    parser.add_argument(
        "--sp_eps",
        type=float,
        default=1e-8,
    )
    parser.add_argument(
        "--sp_feature_norm",
        type=str,
        default="graph_fro",
        choices=[
            "none",
            "row_l2",
            "graph_fro",
        ],
    )
    parser.add_argument(
        "--sp_signature_mode",
        type=str,
        default="log_delta",
        choices=[
            "log_delta",
            "delta",
            "after",
        ],
    )
    parser.add_argument(
        "--sp_max_batches",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--hytg_split_gain_min",
        type=float,
        default=0.10,
    )

    return parser.parse_args()


def main():
    cli = parse_args()
    args = config.args
    configure_reproducibility(
    args.seed
   )

    # Seed
    args.seed = cli.seed
    set_seed(args.seed)

    # Device
    args.use_cuda = bool(cli.use_cuda)
    args.gpuid = cli.gpuid

    # Basic
    args.root = cli.root
    args.result_root = cli.result_root
    seed_suffix = f"_seed_{args.seed}"

    if str(cli.exp).endswith(seed_suffix):
        resolved_exp_name = str(cli.exp)
    else:
        resolved_exp_name = f"{cli.exp}{seed_suffix}"

    args.exp_name = resolved_exp_name
    args.exp = resolved_exp_name

    # Task and data
    args.scenario = cli.scenario
    args.task = cli.task
    args.dataset = [
        item.strip()
        for item in cli.dataset.split(",")
    ]
    args.simulation_mode = cli.simulation
    args.num_clients = cli.clients
    args.split = cli.split
    args.train_val_test = cli.train_val_test
    args.skew_alpha = cli.skew_alpha
    args.split_file = cli.split_file
    args.graph_data_on_cpu = bool(cli.graph_data_on_cpu)
    args.cache_graph_batches = bool(
        cli.cache_graph_batches
    )

    # Algorithm and model
    args.fl_algorithm = cli.algorithm.lower()
    args.model = [
        item.strip().lower()
        for item in cli.model.split(",")
    ]

    # Model hyperparameters
    args.hid_dim = cli.hid_dim
    args.num_layers = cli.num_layers
    args.dropout = cli.dropout

    # Training
    args.num_rounds = cli.rounds
    args.num_epochs = cli.global_epochs
    args.client_frac = cli.client_frac
    args.sample_rate = cli.client_frac
    args.batch_size = cli.batch_size
    args.optim = cli.optim

    # Set both names. BaseTask historically consumes args.lr, while newer
    # clients/scripts use args.local_lr.
    args.local_lr = cli.local_lr
    args.lr = cli.local_lr

    args.weight_decay = cli.weight_decay
    args.agg_weight = cli.agg_weight
    args.private_input_layer = bool(
        cli.private_input_layer
    )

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
    args.adapter_scale_candidates = (
        cli.adapter_scale_candidates
    )
    args.adapter_warmup_rounds = (
        cli.adapter_warmup_rounds
    )
    args.adapter_gate_metric = cli.adapter_gate_metric
    # FedSLA-HyTG v1
    args.hytg_mode = cli.hytg_mode
    args.hytg_seq_length = cli.hytg_seq_length
    args.hytg_split_start = cli.hytg_split_start
    args.hytg_split_dispersion = (
        cli.hytg_split_dispersion
    )
    args.hytg_min_cluster_size = (
        cli.hytg_min_cluster_size
    )
    args.hytg_max_clusters = cli.hytg_max_clusters
    args.hytg_standardize = bool(
        cli.hytg_standardize
    )
    args.hytg_signature_layer = (
        cli.hytg_signature_layer
    )
    args.hytg_common_init = bool(
        cli.hytg_common_init
    )
    # FedSLA-HyTG validation-utility routing
    args.hytg_utility_enabled = bool(
        cli.hytg_utility_enabled
    )
    args.hytg_utility_metric = (
        cli.hytg_utility_metric
    )
    args.hytg_utility_candidates = (
        cli.hytg_utility_candidates
    )
    args.hytg_utility_margin = (
        cli.hytg_utility_margin
    )
    args.hytg_utility_loss_margin = (
        cli.hytg_utility_loss_margin
    )
    # HyTG-SP-GIN
    args.sp_k = cli.sp_k
    args.sp_eps = cli.sp_eps
    args.sp_feature_norm = cli.sp_feature_norm
    args.sp_signature_mode = cli.sp_signature_mode
    args.sp_max_batches = cli.sp_max_batches
    args.hytg_split_gain_min = cli.hytg_split_gain_min





    # GCFL+
    args.gcfl_eps1 = cli.gcfl_eps1
    args.gcfl_eps2 = cli.gcfl_eps2
    args.gcfl_seq_length = cli.gcfl_seq_length
    args.gcfl_standardize = bool(
        cli.gcfl_standardize
    )

    # FedStar
    args.fedstar_n_rw = cli.fedstar_n_rw
    args.fedstar_n_dg = cli.fedstar_n_dg
    args.fedstar_type_init = cli.fedstar_type_init

    # FedSLA-SUPA
    args.spectral_update_agg = bool(
        cli.spectral_update_agg
    )
    args.supa_beta = cli.supa_beta
    args.supa_tau = cli.supa_tau
    args.supa_start_round = cli.supa_start_round
    args.supa_layers = cli.supa_layers
    args.supa_normalize = cli.supa_normalize
    args.supa_include_sample_weight = bool(
        cli.supa_include_sample_weight
    )
    args.supa_center_fingerprint = bool(
        cli.supa_center_fingerprint
    )
    args.supa_mask_self = bool(cli.supa_mask_self)
    args.supa_adaptive_beta = bool(
        cli.supa_adaptive_beta
    )
    args.supa_min_beta = cli.supa_min_beta
    args.supa_conf_threshold = (
        cli.supa_conf_threshold
    )
    args.supa_blend_scope = (
        cli.supa_blend_scope
    )

    args.supa_route_mode = cli.supa_route_mode
    args.supa_anchor_mode = cli.supa_anchor_mode
    args.bsr_grid_size = cli.bsr_grid_size
    args.bsr_band_edges = cli.bsr_band_edges
    args.bsr_similarity = cli.bsr_similarity
    args.bsr_direction_weight = (
        cli.bsr_direction_weight
    )
    args.bsr_energy_tau = cli.bsr_energy_tau
    args.bsr_recon_ridge = cli.bsr_recon_ridge
    args.bsr_band_gate = bool(
        cli.bsr_band_gate
    )
    args.bsr_classifier_route = (
        cli.bsr_classifier_route
    )
    args.bscr_ema_mu = cli.bscr_ema_mu
    args.bscr_peer_k = cli.bscr_peer_k
    args.bscr_mutual_topk = bool(cli.bscr_mutual_topk)
    args.bscr_lambda_max = cli.bscr_lambda_max
    args.bscr_lambda_floor = cli.bscr_lambda_floor
    args.bscr_stability_threshold = (
        cli.bscr_stability_threshold
    )
    args.bscr_alpha_min = cli.bscr_alpha_min
    args.bscr_alpha_max = cli.bscr_alpha_max
    args.bscr_agreement_gate = bool(
        cli.bscr_agreement_gate
    )
    args.bscr_agreement_mode = (
        cli.bscr_agreement_mode
    )
    args.bscr_agreement_margin = (
        cli.bscr_agreement_margin
    )
    args.bscr_agreement_temperature = (
        cli.bscr_agreement_temperature
    )
    args.bscr_strength_mode = (
        cli.bscr_strength_mode
    )
    args.bscr_peer_lambda_max = (
        cli.bscr_peer_lambda_max
    )
    args.bscr_peer_conf_threshold = (
        cli.bscr_peer_conf_threshold
    )
    args.bscr_warmup_rounds = cli.bscr_warmup_rounds
    args.bscr_classifier_route = cli.bscr_classifier_route

    # FedSSP
    args.fedssp_heads = cli.fedssp_heads
    args.pref_alpha = cli.pref_alpha
    args.pgpa_tau = cli.pgpa_tau
    args.fedssp_share_mode = cli.fedssp_share_mode
    args.fedssp_use_cache = bool(
        cli.fedssp_use_cache
    )
    args.fedssp_momentum = cli.fedssp_momentum

    # Metrics and saving
    args.metrics = ["accuracy", "macro_f1"]
    args.evaluation_mode = "local_model_on_local_data"
    args.save_metrics_csv = True
    args.save_client_metrics = True

    # Spectral analysis
    args.save_spectral = bool(cli.save_spectral)
    args.log_spectral_every = cli.log_spectral_every
    args.spectral_layers = (
        None
        if cli.spectral_layers.lower() == "none"
        else cli.spectral_layers
    )
    args.spectral_bins = cli.spectral_bins
    args.spectral_reduce = cli.spectral_reduce
    args.spectral_max_graphs = (
        cli.spectral_max_graphs
    )

    print("=" * 80)
    print("Experiment configuration")
    print("=" * 80)
    fields = {
        "exp_name": args.exp_name,
        "seed": args.seed,
        "algorithm": args.fl_algorithm,
        "model": args.model,
        "dataset": args.dataset,
        "split_file": args.split_file,
        "simulation": args.simulation_mode,
        "num_clients": args.num_clients,
        "num_rounds": args.num_rounds,
        "hid_dim": args.hid_dim,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "local_lr": args.local_lr,
        "effective_lr": args.lr,
        "batch_size": args.batch_size,
        "global_epochs": args.global_epochs,
        "graph_data_on_cpu": args.graph_data_on_cpu,
        "cache_graph_batches": args.cache_graph_batches,
        "cheb_k": args.cheb_k,
        "adapter_rank": args.adapter_rank,
        "adapter_alpha": args.adapter_alpha,
        "adapter_reg": args.adapter_reg,
        "fedprox_mu": args.fedprox_mu,
        "adapter_epochs": args.adapter_epochs,
        "agg_weight": args.agg_weight,
        "spectral_update_agg": args.spectral_update_agg,
        "supa_beta": args.supa_beta,
        "supa_tau": args.supa_tau,
        "supa_center_fingerprint": (
            args.supa_center_fingerprint
        ),
        "supa_mask_self": args.supa_mask_self,
        "supa_adaptive_beta": (
            args.supa_adaptive_beta
        ),
        "supa_min_beta": args.supa_min_beta,
        "supa_conf_threshold": (
            args.supa_conf_threshold
        ),
        "supa_blend_scope": args.supa_blend_scope,

        "supa_route_mode": args.supa_route_mode,
        "supa_anchor_mode": args.supa_anchor_mode,
        "bsr_grid_size": args.bsr_grid_size,
        "bsr_band_edges": args.bsr_band_edges,
        "bsr_similarity": args.bsr_similarity,
        "bsr_direction_weight": (
            args.bsr_direction_weight
        ),
        "bsr_energy_tau": args.bsr_energy_tau,
        "bsr_recon_ridge": args.bsr_recon_ridge,
        "bsr_band_gate": args.bsr_band_gate,
        "bsr_classifier_route": (
            args.bsr_classifier_route
        ),

        "bscr_ema_mu": args.bscr_ema_mu,
        "bscr_peer_k": args.bscr_peer_k,
        "bscr_mutual_topk": args.bscr_mutual_topk,
        "bscr_lambda_max": args.bscr_lambda_max,
        "bscr_lambda_floor": args.bscr_lambda_floor,
        "bscr_stability_threshold": (
            args.bscr_stability_threshold
        ),
        "bscr_alpha_min": args.bscr_alpha_min,
        "bscr_alpha_max": args.bscr_alpha_max,
        "bscr_agreement_gate": args.bscr_agreement_gate,
        "bscr_agreement_mode": (
            args.bscr_agreement_mode
        ),
        "bscr_agreement_margin": (
            args.bscr_agreement_margin
        ),
        "bscr_agreement_temperature": (
            args.bscr_agreement_temperature
        ),
        "bscr_strength_mode": (
            args.bscr_strength_mode
        ),
        "bscr_peer_lambda_max": (
            args.bscr_peer_lambda_max
        ),
        "bscr_peer_conf_threshold": (
            args.bscr_peer_conf_threshold
        ),
        "bscr_warmup_rounds": args.bscr_warmup_rounds,
        "bscr_classifier_route": args.bscr_classifier_route,
        "gcfl_eps1": args.gcfl_eps1,
        "gcfl_eps2": args.gcfl_eps2,
        "gcfl_seq_length": args.gcfl_seq_length,
        "gcfl_standardize": args.gcfl_standardize,
        "fedstar_n_rw": args.fedstar_n_rw,
        "fedstar_n_dg": args.fedstar_n_dg,
        "fedstar_type_init": args.fedstar_type_init,
        "local_head": args.local_head,

        "upload_adapter": args.upload_adapter,
        "safe_adapter": args.safe_adapter,
        "adapter_epochs": args.adapter_epochs,
        "global_epochs": args.global_epochs,
        "total_local_epochs": (
            args.adapter_epochs + args.global_epochs
        ),
        "adapter_gate_metric": args.adapter_gate_metric,
        "supa_route_mode": args.supa_route_mode,
        "supa_anchor_mode": args.supa_anchor_mode,
        "hytg_mode": args.hytg_mode,
        "hytg_seq_length": args.hytg_seq_length,
        "hytg_split_start": args.hytg_split_start,
        "hytg_split_dispersion": (
            args.hytg_split_dispersion
        ),
        "hytg_min_cluster_size": (
            args.hytg_min_cluster_size
        ),
        "hytg_max_clusters": args.hytg_max_clusters,
        "hytg_standardize": args.hytg_standardize,
        "hytg_signature_layer": (
            args.hytg_signature_layer
        ),
        "hytg_common_init": args.hytg_common_init,
        "hytg_utility_enabled": (
            args.hytg_utility_enabled
        ),
        "hytg_utility_metric": (
            args.hytg_utility_metric
        ),
        "hytg_utility_candidates": (
            args.hytg_utility_candidates
        ),
        "hytg_utility_margin": (
            args.hytg_utility_margin
        ),
        "hytg_utility_loss_margin": (
            args.hytg_utility_loss_margin
        ),
        "sp_k": args.sp_k,
        "sp_eps": args.sp_eps,
        "sp_feature_norm": args.sp_feature_norm,
        "sp_signature_mode": args.sp_signature_mode,
        "sp_max_batches": args.sp_max_batches,
        "hytg_split_gain_min": args.hytg_split_gain_min,
    }
    for name, value in fields.items():
        print(f"{name} : {value}")
    print("=" * 80)

    trainer = FGLTrainer(args)
    trainer.train()


if __name__ == "__main__":
    main()