#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Strict protocol-aligned FedSSP runner for OpenFGL graph_fl_topology_skew.

This runner preserves the official FedSSP model/client/server/training modules,
but reconstructs the exact OpenFGL client-local graph partitions and applies
the canonical local train/val/test indices used by FedSLA.

Important:
- topology split indices are LOCAL indices within each OpenFGL client dataset;
- all clients can share the same dataset name, so client_id is used as key;
- official FedSSP uniform client aggregation is preserved;
- evaluation output is compatible with analyze_topology5_bsr_v1.py.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch_geometric.loader import DataLoader

THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openfgl.data.distributed_dataset_loader import FGLDataset  # noqa: E402

from models import SSP, Split_model  # noqa: E402
from client import Client_GC  # noqa: E402
from server import Server  # noqa: E402
from training import proscess_loader  # noqa: E402
from utils import get_numGraphLabels, init_structure_encoding  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(model: nn.Module) -> int:
    return int(
        sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )
    )


def count_shared_fedssp_params(model: nn.Module) -> int:
    total = 0
    for name, parameter in model.named_parameters():
        if (
            parameter.requires_grad
            and "encoder" in name
            and "atom" not in name
        ):
            total += parameter.numel()

    if total == 0:
        total = count_params(model)

    return int(total)


def load_split_file(
    split_file: str,
) -> Tuple[dict, list]:
    path = Path(split_file)
    with path.open("r", encoding="utf-8") as handle:
        split_obj = json.load(handle)

    clients = split_obj.get("clients")
    if not isinstance(clients, list) or not clients:
        raise ValueError(
            f"{path}: expected a non-empty 'clients' list"
        )

    return split_obj, clients


def build_openfgl_args(
    *,
    root: str,
    dataset: str,
    clients: int,
) -> SimpleNamespace:
    return SimpleNamespace(
        root=root,
        scenario="graph_fl",
        task="graph_cls",
        dataset=[dataset],
        simulation_mode="graph_fl_topology_skew",
        num_clients=clients,
        skew_alpha=0.5,
        dirichlet_alpha=0.5,
        louvain_resolution=1.0,
        metis_num_coms=clients,
        train_val_test="0.6-0.2-0.2",
        split="0.6-0.2-0.2",
    )


def subset_local_graphs(
    local_dataset,
    indices: Iterable[int],
) -> List:
    output = []
    for raw_index in indices:
        index = int(raw_index)
        if index < 0 or index >= len(local_dataset):
            raise IndexError(
                f"Local graph index {index} is outside "
                f"[0, {len(local_dataset)})"
            )

        graph = local_dataset[index]
        output.append(copy.deepcopy(graph))

    return output


def validate_split_metadata(
    *,
    split_obj: dict,
    client_splits: list,
    dataset: str,
    clients: int,
) -> None:
    split_dataset = split_obj.get("dataset")
    if split_dataset is not None and split_dataset != dataset:
        raise ValueError(
            f"Split dataset is {split_dataset}, "
            f"but --dataset is {dataset}"
        )

    if len(client_splits) != clients:
        raise ValueError(
            f"Split contains {len(client_splits)} clients, "
            f"but --clients is {clients}"
        )

    client_ids = sorted(
        int(client["client_id"])
        for client in client_splits
    )
    expected = list(range(clients))
    if client_ids != expected:
        raise ValueError(
            f"Split client ids are {client_ids}; expected {expected}"
        )

    for client in client_splits:
        client_dataset = client.get("dataset")
        if client_dataset is not None and client_dataset != dataset:
            raise ValueError(
                f"Client {client['client_id']} dataset is "
                f"{client_dataset}; expected {dataset}"
            )


def prepare_data_from_split(args) -> Dict[int, tuple]:
    split_obj, client_splits = load_split_file(
        args.split_file
    )
    validate_split_metadata(
        split_obj=split_obj,
        client_splits=client_splits,
        dataset=args.dataset,
        clients=args.clients,
    )

    print("=" * 80)
    print("Using OpenFGL topology-skew canonical split")
    print(f"split_file: {args.split_file}")
    print(f"split_name: {split_obj.get('name')}")
    print(f"split_seed: {split_obj.get('seed')}")
    print(f"dataset: {args.dataset}")
    print(f"clients: {args.clients}")
    print("=" * 80)

    fgl_args = build_openfgl_args(
        root=args.datapath,
        dataset=args.dataset,
        clients=args.clients,
    )
    fgl_dataset = FGLDataset(fgl_args)

    if len(fgl_dataset.local_data) != args.clients:
        raise RuntimeError(
            "OpenFGL local partition count mismatch: "
            f"{len(fgl_dataset.local_data)} != {args.clients}"
        )

    split_by_client = {
        int(client["client_id"]): client
        for client in client_splits
    }

    prepared: Dict[int, tuple] = {}

    for client_id in range(args.clients):
        client_split = split_by_client[client_id]
        local_dataset = fgl_dataset.local_data[client_id]

        expected_size = int(client_split["num_graphs"])
        actual_size = len(local_dataset)
        if actual_size != expected_size:
            raise RuntimeError(
                f"Client {client_id} local partition mismatch: "
                f"split says {expected_size}, OpenFGL loaded {actual_size}. "
                "Use the same OpenFGL processed topology partition that was "
                "used to create the canonical split files."
            )

        train_idx = list(client_split["train_idx"])
        val_idx = list(client_split["val_idx"])
        test_idx = list(client_split["test_idx"])

        all_indices = train_idx + val_idx + test_idx
        if len(all_indices) != len(set(map(int, all_indices))):
            raise ValueError(
                f"Client {client_id}: split indices overlap"
            )
        if len(all_indices) != actual_size:
            raise ValueError(
                f"Client {client_id}: train/val/test cover "
                f"{len(all_indices)} of {actual_size} graphs"
            )

        graphs_train = subset_local_graphs(
            local_dataset,
            train_idx,
        )
        graphs_val = subset_local_graphs(
            local_dataset,
            val_idx,
        )
        graphs_test = subset_local_graphs(
            local_dataset,
            test_idx,
        )

        if not graphs_train:
            raise RuntimeError(
                f"Client {client_id} has an empty training split"
            )

        graphs_train = init_structure_encoding(
            args,
            gs=graphs_train,
            type_init=args.type_init,
        )
        graphs_val = init_structure_encoding(
            args,
            gs=graphs_val,
            type_init=args.type_init,
        )
        graphs_test = init_structure_encoding(
            args,
            gs=graphs_test,
            type_init=args.type_init,
        )

        train_generator = torch.Generator()
        train_generator.manual_seed(
            int(args.seed) * 100_003
            + client_id * 1_009
            + 17
        )

        dataloaders = {
            "train": DataLoader(
                graphs_train,
                batch_size=args.batch_size,
                shuffle=True,
                generator=train_generator,
            ),
            "val": DataLoader(
                graphs_val,
                batch_size=args.batch_size,
                shuffle=False,
            ),
            "test": DataLoader(
                graphs_test,
                batch_size=args.batch_size,
                shuffle=False,
            ),
        }

        num_node_features = int(
            graphs_train[0].num_node_features
        )
        num_graph_labels = int(
            get_numGraphLabels(graphs_train)
        )
        client_name = (
            f"{args.dataset}_topology_client_{client_id}"
        )

        prepared[client_id] = (
            dataloaders,
            num_node_features,
            num_graph_labels,
            len(graphs_train),
            len(graphs_val),
            len(graphs_test),
            client_id,
            client_name,
        )

        train_labels = [
            int(graph.y.view(-1)[0].item())
            for graph in graphs_train
        ]
        unique_labels, counts = np.unique(
            train_labels,
            return_counts=True,
        )
        label_hist = {
            int(label): int(count)
            for label, count in zip(
                unique_labels,
                counts,
            )
        }

        print(
            f"client={client_id} "
            f"train/val/test="
            f"{len(graphs_train)}/"
            f"{len(graphs_val)}/"
            f"{len(graphs_test)} "
            f"node_dim={num_node_features} "
            f"labels={num_graph_labels} "
            f"train_label_hist={label_hist}"
        )

    feature_dims = {
        pack[1]
        for pack in prepared.values()
    }
    label_counts = {
        pack[2]
        for pack in prepared.values()
    }
    if len(feature_dims) != 1:
        raise RuntimeError(
            f"FedSSP topology clients have inconsistent "
            f"feature dimensions: {feature_dims}"
        )
    if len(label_counts) != 1:
        raise RuntimeError(
            f"FedSSP topology clients have inconsistent "
            f"label counts: {label_counts}"
        )

    return prepared


def setup_clients(
    prepared_data: Dict[int, tuple],
    args,
):
    clients = []

    for client_id in sorted(prepared_data):
        (
            dataloaders,
            num_node_features,
            num_graph_labels,
            train_size,
            val_size,
            test_size,
            stored_client_id,
            client_name,
        ) = prepared_data[client_id]

        if stored_client_id != client_id:
            raise RuntimeError(
                "Internal client ordering mismatch"
            )

        first_batch = next(
            iter(dataloaders["train"])
        )
        node_feature_dim = [
            int(first_batch.x.size(1))
        ]
        edge_feature_dim = 0

        former = SSP(
            num_graph_labels,
            args.nlayer,
            node_feature_dim,
            edge_feature_dim,
            node_feature_dim[0],
            args.head,
            args.hidden,
        )
        head = former.fc
        former.fc = nn.Identity()
        model = Split_model(
            former,
            head,
        ).to(args.device)

        optimizer = torch.optim.Adam(
            filter(
                lambda parameter: parameter.requires_grad,
                model.parameters(),
            ),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

        client = Client_GC(
            copy.deepcopy(model),
            client_id,
            client_name,
            train_size,
            dataloaders,
            optimizer,
            args,
        )
        client.val_size = val_size
        client.test_size = test_size
        clients.append(client)

    if len(clients) != args.clients:
        raise RuntimeError(
            f"Built {len(clients)} FedSSP clients; "
            f"expected {args.clients}"
        )

    server_model = copy.deepcopy(
        clients[0].model
    )
    server = Server(
        server_model,
        args.device,
    )
    return clients, server


def eval_client_split(
    client,
    split_name: str,
    device: torch.device,
):
    model = client.model
    model.eval()

    if split_name == "train":
        batches = client.train_preprocessed_batches
    elif split_name == "val":
        batches = client.val_preprocessed_batches
    elif split_name == "test":
        batches = client.test_preprocessed_batches
    else:
        raise ValueError(split_name)

    total_loss = 0.0
    total_graphs = 0
    correct = 0
    y_true: List[int] = []
    y_pred: List[int] = []

    with torch.no_grad():
        for (
            edge_encoding,
            node_encoding,
            graph,
            length,
            label,
            num_graphs,
        ) in batches:
            edge_encoding = edge_encoding.to(
                device
            )
            node_encoding = node_encoding.to(
                device
            )
            graph = graph.to(device)
            length = length.to(device)
            label = label.to(device)
            features = graph.ndata["feat"].to(
                device
            )

            _, prediction = model(
                edge_encoding,
                node_encoding,
                graph,
                length,
                features,
            )
            loss = model.loss(
                prediction,
                label,
            )
            predicted_label = prediction.argmax(
                dim=1
            )

            correct += (
                predicted_label.eq(label)
                .sum()
                .item()
            )
            total_loss += (
                loss.item()
                * int(num_graphs)
            )
            total_graphs += int(num_graphs)

            y_true.extend(
                label.detach()
                .cpu()
                .tolist()
            )
            y_pred.extend(
                predicted_label.detach()
                .cpu()
                .tolist()
            )

    accuracy = correct / max(
        total_graphs,
        1,
    )
    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    average_loss = total_loss / max(
        total_graphs,
        1,
    )

    return (
        average_loss,
        accuracy,
        macro_f1,
    )


def evaluate_all(
    clients,
    device: torch.device,
):
    client_rows = []
    val_accs = []
    test_accs = []
    val_f1s = []
    test_f1s = []

    for client in clients:
        (
            loss_val,
            acc_val,
            f1_val,
        ) = eval_client_split(
            client,
            "val",
            device,
        )
        (
            loss_test,
            acc_test,
            f1_test,
        ) = eval_client_split(
            client,
            "test",
            device,
        )

        client_rows.append(
            {
                "client": client.id,
                "client_id": client.id,
                "dataset": client.name,
                "loss_val": loss_val,
                "accuracy_val": acc_val,
                "val_accuracy": acc_val,
                "macro_f1_val": f1_val,
                "val_macro_f1": f1_val,
                "loss_test": loss_test,
                "accuracy_test": acc_test,
                "test_accuracy": acc_test,
                "macro_f1_test": f1_test,
                "test_macro_f1": f1_test,
            }
        )

        val_accs.append(acc_val)
        test_accs.append(acc_test)
        val_f1s.append(f1_val)
        test_f1s.append(f1_test)

    summary = {
        "curr_val_accuracy": float(
            np.mean(val_accs)
        ),
        "curr_test_accuracy": float(
            np.mean(test_accs)
        ),
        "worst_val_accuracy": float(
            np.min(val_accs)
        ),
        "std_val_accuracy": float(
            np.std(val_accs)
        ),
        "worst_test_accuracy": float(
            np.min(test_accs)
        ),
        "std_test_accuracy": float(
            np.std(test_accs)
        ),
        "curr_val_macro_f1": float(
            np.mean(val_f1s)
        ),
        "curr_test_macro_f1": float(
            np.mean(test_f1s)
        ),
        "worst_val_macro_f1": float(
            np.min(val_f1s)
        ),
        "std_val_macro_f1": float(
            np.std(val_f1s)
        ),
        "worst_test_macro_f1": float(
            np.min(test_f1s)
        ),
        "std_test_macro_f1": float(
            np.std(test_f1s)
        ),
    }
    return summary, client_rows


def run(args, clients, server) -> None:
    device = torch.device(args.device)

    print(
        "Preprocessing train/val/test loaders "
        "by official FedSSP routine..."
    )
    for client in clients:
        dataloaders = client.dataLoader
        client.train_preprocessed_batches = (
            proscess_loader(
                dataloaders["train"],
                device,
            )
        )
        client.val_preprocessed_batches = (
            proscess_loader(
                dataloaders["val"],
                device,
            )
        )
        client.test_preprocessed_batches = (
            proscess_loader(
                dataloaders["test"],
                device,
            )
        )

    server.clients = clients
    server.selected_clients = clients
    for client in clients:
        client.train_samples = (
            client.train_size
        )

    shared_params = count_shared_fedssp_params(
        clients[0].model
    )
    total_params = count_params(
        clients[0].model
    )

    best = {
        "best_round": -1,
        "best_val_accuracy": -1.0,
        "best_test_accuracy": -1.0,
        "best_worst_test_accuracy": -1.0,
        "best_val_macro_f1": -1.0,
        "best_test_macro_f1": -1.0,
        "best_worst_test_macro_f1": -1.0,
    }

    metrics_rows = []
    client_metric_rows = []

    for round_id in range(
        args.num_rounds
    ):
        if round_id == 0:
            selected_clients = clients
        else:
            selected_clients = (
                server.randomSample_clients(
                    clients,
                    1.0,
                )
            )

        server.selected_clients = (
            selected_clients
        )
        server.clients = clients

        for client in selected_clients:
            client.local_train(
                args.local_epoch
            )

        if round_id != 0:
            for index in range(
                len(server.uploaded_weights)
            ):
                server.uploaded_weights[index] = (
                    1.0
                    / len(
                        server.selected_clients
                    )
                )

            global_consensus = 0
            for client_id, weight in zip(
                server.uploaded_ids,
                server.uploaded_weights,
            ):
                global_consensus += (
                    server.clients[
                        client_id
                    ].current_mean
                    * weight
                )

            for client in (
                server.selected_clients
            ):
                client.global_consensus = (
                    global_consensus.data.clone()
                )

            server.receive_models_SSP()
            server.aggregate_parameters_SSP()
            server.send_models_SSP()
        else:
            server.uploaded_ids = []
            server.uploaded_weights = []

            for client in (
                server.selected_clients
            ):
                server.uploaded_ids.append(
                    client.id
                )
                server.uploaded_weights.append(
                    1.0
                    / len(
                        server.selected_clients
                    )
                )

            global_consensus = 0
            for client_id, weight in zip(
                server.uploaded_ids,
                server.uploaded_weights,
            ):
                global_consensus += (
                    server.clients[
                        client_id
                    ].current_mean
                    * weight
                )

            for client in (
                server.selected_clients
            ):
                client.global_consensus = (
                    global_consensus.data.clone()
                )

        summary, client_rows = evaluate_all(
            clients,
            device,
        )

        if (
            summary["curr_val_accuracy"]
            >= best["best_val_accuracy"]
        ):
            best.update(
                {
                    "best_round": round_id,
                    "best_val_accuracy": (
                        summary[
                            "curr_val_accuracy"
                        ]
                    ),
                    "best_test_accuracy": (
                        summary[
                            "curr_test_accuracy"
                        ]
                    ),
                    "best_worst_test_accuracy": (
                        summary[
                            "worst_test_accuracy"
                        ]
                    ),
                    "best_val_macro_f1": (
                        summary[
                            "curr_val_macro_f1"
                        ]
                    ),
                    "best_test_macro_f1": (
                        summary[
                            "curr_test_macro_f1"
                        ]
                    ),
                    "best_worst_test_macro_f1": (
                        summary[
                            "worst_test_macro_f1"
                        ]
                    ),
                }
            )

        row = {
            "round": round_id,
            "current_round": round_id,
            **summary,
            **best,
            "upload_params": shared_params,
            "download_params": shared_params,
            "total_comm_params": (
                2 * shared_params
            ),
            "total_model_params": total_params,
            "adapter_params_avg": 0,
            "aggregation_mode": (
                "fedssp_official_uniform"
            ),
        }
        metrics_rows.append(row)

        for client_row in client_rows:
            output_row = dict(client_row)
            output_row["round"] = round_id
            output_row["current_round"] = (
                round_id
            )
            client_metric_rows.append(
                output_row
            )

        pd.DataFrame(
            metrics_rows
        ).to_csv(
            args.output_dir
            / "metrics.csv",
            index=False,
        )
        pd.DataFrame(
            client_metric_rows
        ).to_csv(
            args.output_dir
            / "client_metrics.csv",
            index=False,
        )

        print(
            f"round # {round_id:03d} | "
            f"val_acc="
            f"{summary['curr_val_accuracy']:.4f} "
            f"test_acc="
            f"{summary['curr_test_accuracy']:.4f} "
            f"test_f1="
            f"{summary['curr_test_macro_f1']:.4f} "
            f"worst="
            f"{summary['worst_test_accuracy']:.4f} "
            f"best_round={best['best_round']} "
            f"best_test_acc="
            f"{best['best_test_accuracy']:.4f}"
        )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--exp",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--split_file",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--datapath",
        type=str,
        default="./data",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="PROTEINS",
    )
    parser.add_argument(
        "--clients",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--result_root",
        type=str,
        default="./results",
    )
    parser.add_argument(
        "--num_rounds",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--local_epoch",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.0005,
    )
    parser.add_argument(
        "--nlayer",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--hidden",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
    )
    parser.add_argument(
        "--n_rw",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--n_dg",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--n_ones",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--type_init",
        type=str,
        default="rw_dg",
        choices=[
            "rw",
            "dg",
            "rw_dg",
            "ones",
        ],
    )
    parser.add_argument(
        "--momentum",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--tau_weight",
        type=float,
        default=100.0,
    )
    parser.add_argument(
        "--head",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        args.device = "cpu"

    args.output_dir = (
        Path(args.result_root)
        / f"{args.exp}_seed_{args.seed}"
    )
    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    return args


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    print("=" * 80)
    print(
        "FedSSP strict OpenFGL topology-skew runner"
    )
    print("=" * 80)
    for key, value in vars(args).items():
        if key != "output_dir":
            print(f"{key}: {value}")
    print(f"output_dir: {args.output_dir}")
    print(
        "aggregation_mode: "
        "fedssp_official_uniform"
    )
    print("=" * 80)

    prepared_data = prepare_data_from_split(
        args
    )
    clients, server = setup_clients(
        prepared_data,
        args,
    )
    run(
        args,
        clients,
        server,
    )

    print(
        "Saved metrics:",
        args.output_dir / "metrics.csv",
    )
    print(
        "Saved client metrics:",
        args.output_dir
        / "client_metrics.csv",
    )


if __name__ == "__main__":
    main()