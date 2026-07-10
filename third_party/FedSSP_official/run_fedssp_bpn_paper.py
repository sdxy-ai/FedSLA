#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
FedSSP official-aligned runner for FedSLA-SUPA paper.

This script reuses the official FedSSP implementation modules:
  - models.py
  - client.py
  - server.py
  - training.py
  - utils.py

but uses our paper protocol:
  - BPN cross-domain: BZR, PROTEINS, NCI1
  - one dataset per client
  - 0.6 / 0.2 / 0.2 train/val/test split
  - 100 communication rounds
  - 3 seeds
  - metrics.csv compatible with OpenFGL-style analysis
"""

import argparse
import copy
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import OneHotDegree

# Official FedSSP modules
from models import SSP, Split_model
from client import Client_GC
from server import Server
from training import proscess_loader  # official typo: proscess_loader
from utils import split_data, get_numGraphLabels, init_structure_encoding


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def count_shared_fedssp_params(model: torch.nn.Module) -> int:
    """
    FedSSP server aggregates parameters whose names contain 'encoder'
    and do not contain 'atom'. This follows official server.add_parameters_SSP().
    If no such parameter name is found, fall back to all trainable base params.
    """
    total = 0
    for name, p in model.named_parameters():
        if p.requires_grad and ("encoder" in name) and ("atom" not in name):
            total += p.numel()

    if total == 0:
        total = count_params(model)

    return int(total)


def load_tu_dataset(datapath: str, name: str):
    root = os.path.join(datapath, "TUDataset")

    if name == "IMDB-BINARY":
        return TUDataset(root, name, pre_transform=OneHotDegree(135, cat=False))
    if name == "IMDB-MULTI":
        return TUDataset(root, name, pre_transform=OneHotDegree(88, cat=False))
    if "Letter" in name:
        return TUDataset(root, name, use_node_attr=True)

    return TUDataset(root, name)


def prepare_bpn_data(args):
    """
    Prepare one dataset as one client.
    Default:
      BZR -> client 0
      PROTEINS -> client 1
      NCI1 -> client 2
    """
    splited_data = {}

    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    assert len(datasets) > 0, "No dataset is provided."

    for data_name in datasets:
        tudataset = load_tu_dataset(args.datapath, data_name)
        graphs = [g for g in tudataset]

        print(f" ** {data_name}: total graphs = {len(graphs)}")

        # 0.6 train, 0.4 val+test
        graphs_train, graphs_valtest = split_data(
            graphs,
            train=args.train_ratio,
            test=1.0 - args.train_ratio,
            shuffle=True,
            seed=args.split_seed,
        )

        # split valtest into val/test according to val_ratio/test_ratio
        valtest_sum = args.val_ratio + args.test_ratio
        val_part = args.val_ratio / valtest_sum
        test_part = args.test_ratio / valtest_sum

        graphs_val, graphs_test = split_data(
            graphs_valtest,
            train=val_part,
            test=test_part,
            shuffle=True,
            seed=args.split_seed,
        )

        # official structural initialization
        graphs_train = init_structure_encoding(args, gs=graphs_train, type_init=args.type_init)
        graphs_val = init_structure_encoding(args, gs=graphs_val, type_init=args.type_init)
        graphs_test = init_structure_encoding(args, gs=graphs_test, type_init=args.type_init)

        dataloader_train = DataLoader(graphs_train, batch_size=args.batch_size, shuffle=True)
        dataloader_val = DataLoader(graphs_val, batch_size=args.batch_size, shuffle=False)
        dataloader_test = DataLoader(graphs_test, batch_size=args.batch_size, shuffle=False)

        num_node_features = graphs_train[0].num_node_features
        num_graph_labels = get_numGraphLabels(graphs_train)

        splited_data[data_name] = (
            {"train": dataloader_train, "val": dataloader_val, "test": dataloader_test},
            num_node_features,
            num_graph_labels,
            len(graphs_train),
            len(graphs_val),
            len(graphs_test),
        )

        print(
            f"    train/val/test = {len(graphs_train)}/{len(graphs_val)}/{len(graphs_test)}, "
            f"node_dim={num_node_features}, labels={num_graph_labels}"
        )

    return splited_data


def setup_fedssp_clients(splited_data, args):
    clients = []

    for idx, ds_name in enumerate(splited_data.keys()):
        dataloaders, num_node_features, num_graph_labels, train_size, val_size, test_size = splited_data[ds_name]

        first_batch = next(iter(dataloaders["train"]))
        node_feature_dim = [first_batch.x.size(1)]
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

        # official split: shared base + local head
        head = former.fc
        former.fc = nn.Identity()
        basic_model = Split_model(former, head)

        cmodel_gc = copy.deepcopy(basic_model).to(args.device)
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, cmodel_gc.parameters()),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

        client = Client_GC(
            copy.deepcopy(cmodel_gc),
            idx,
            ds_name,
            train_size,
            dataloaders,
            optimizer,
            args,
        )

        clients.append(client)

    smodel = copy.deepcopy(clients[0].model)
    server = Server(smodel, args.device)

    return clients, server


def eval_client_split(client, split_name: str, device: torch.device):
    """
    Evaluate one client on val/test/train preprocessed batches.
    Return loss, acc, macro_f1.
    """
    model = client.model
    model.eval()

    if split_name == "val":
        batches = client.val_preprocessed_batches
    elif split_name == "test":
        batches = client.test_preprocessed_batches
    elif split_name == "train":
        batches = client.train_preprocessed_batches
    else:
        raise ValueError(split_name)

    total_loss = 0.0
    total_graphs = 0
    correct = 0
    y_true = []
    y_pred = []

    with torch.no_grad():
        for e, u, g, length, label, num_graphs in batches:
            e = e.to(device)
            u = u.to(device)
            g = g.to(device)
            length = length.to(device)
            label = label.to(device)

            x = g.ndata["feat"]
            x = x.to(device)

            rep, pred = model(e, u, g, length, x)
            loss = model.loss(pred, label)

            pred_label = pred.argmax(dim=1)
            correct += pred_label.eq(label).sum().item()
            total_loss += loss.item() * int(num_graphs)
            total_graphs += int(num_graphs)

            y_true.extend(label.detach().cpu().tolist())
            y_pred.extend(pred_label.detach().cpu().tolist())

    acc = correct / max(total_graphs, 1)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    loss = total_loss / max(total_graphs, 1)

    return loss, acc, macro_f1


def evaluate_all_clients(clients, device):
    client_rows = []
    val_accs, test_accs = [], []
    val_f1s, test_f1s = [], []

    for client in clients:
        loss_val, acc_val, f1_val = eval_client_split(client, "val", device)
        loss_test, acc_test, f1_test = eval_client_split(client, "test", device)

        client_rows.append(
            {
                "client": client.id,
                "dataset": client.name,
                "loss_val": loss_val,
                "accuracy_val": acc_val,
                "macro_f1_val": f1_val,
                "loss_test": loss_test,
                "accuracy_test": acc_test,
                "macro_f1_test": f1_test,
            }
        )

        val_accs.append(acc_val)
        test_accs.append(acc_test)
        val_f1s.append(f1_val)
        test_f1s.append(f1_test)

    summary = {
        "curr_val_accuracy": float(np.mean(val_accs)),
        "curr_test_accuracy": float(np.mean(test_accs)),
        "worst_test_accuracy": float(np.min(test_accs)),
        "std_test_accuracy": float(np.std(test_accs)),
        "curr_val_macro_f1": float(np.mean(val_f1s)),
        "curr_test_macro_f1": float(np.mean(test_f1s)),
        "worst_test_macro_f1": float(np.min(test_f1s)),
        "std_test_macro_f1": float(np.std(test_f1s)),
    }

    return summary, client_rows


def run_fedssp(args, clients, server):
    device = torch.device(args.device)

    print("Preprocessing batches with official FedSSP spectral routine ...")
    for client in clients:
        dataloaders = client.dataLoader
        client.train_preprocessed_batches = proscess_loader(dataloaders["train"], device)
        client.val_preprocessed_batches = proscess_loader(dataloaders["val"], device)
        client.test_preprocessed_batches = proscess_loader(dataloaders["test"], device)

    server.clients = clients
    server.selected_clients = clients

    # Use dataset size as train_samples for reporting; official aggregation is uniform in add_parameters_SSP.
    for client in clients:
        client.train_samples = client.train_size

    shared_params = count_shared_fedssp_params(clients[0].model)
    total_params = count_params(clients[0].model)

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

    print("\nRunning FedSSP official-aligned ...")

    for c_round in range(args.num_rounds):
        round_id = c_round

        if c_round == 0:
            selected_clients = clients
        else:
            selected_clients = server.randomSample_clients(clients, 1.0)

        server.selected_clients = selected_clients
        server.clients = clients

        for client in selected_clients:
            client.local_train(args.local_epoch)

        # Replicate official consensus + aggregation logic with full participation.
        if c_round != 0:
            # Use uniform weights for consensus, following official aggregation behavior.
            for i, _ in enumerate(server.uploaded_weights):
                server.uploaded_weights[i] = 1.0 / len(server.selected_clients)

            global_consensus = 0
            for cid, w in zip(server.uploaded_ids, server.uploaded_weights):
                global_consensus += server.clients[cid].current_mean * w

            for client in server.selected_clients:
                client.global_consensus = global_consensus.data.clone()

            server.receive_models_SSP()
            server.aggregate_parameters_SSP()
            server.send_models_SSP()

        else:
            server.uploaded_ids = []
            server.uploaded_weights = []

            for client in server.selected_clients:
                server.uploaded_ids.append(client.id)
                server.uploaded_weights.append(1.0 / len(server.selected_clients))

            global_consensus = 0
            for cid, w in zip(server.uploaded_ids, server.uploaded_weights):
                global_consensus += server.clients[cid].current_mean * w

            for client in server.selected_clients:
                client.global_consensus = global_consensus.data.clone()

        summary, client_rows = evaluate_all_clients(clients, device)

        if summary["curr_val_accuracy"] >= best["best_val_accuracy"]:
            best.update(
                {
                    "best_round": round_id,
                    "best_val_accuracy": summary["curr_val_accuracy"],
                    "best_test_accuracy": summary["curr_test_accuracy"],
                    "best_worst_test_accuracy": summary["worst_test_accuracy"],
                    "best_val_macro_f1": summary["curr_val_macro_f1"],
                    "best_test_macro_f1": summary["curr_test_macro_f1"],
                    "best_worst_test_macro_f1": summary["worst_test_macro_f1"],
                }
            )

        row = {
            "round": round_id,
            **summary,
            **best,
            "upload_params": shared_params,
            "download_params": shared_params,
            "total_comm_params": 2 * shared_params,
            "total_model_params": total_params,
            "adapter_params_avg": 0,
        }
        metrics_rows.append(row)

        for cr in client_rows:
            cr = dict(cr)
            cr["round"] = round_id
            client_metric_rows.append(cr)

        print(
            f"round # {round_id:03d} | "
            f"val_acc={summary['curr_val_accuracy']:.4f} "
            f"test_acc={summary['curr_test_accuracy']:.4f} "
            f"test_f1={summary['curr_test_macro_f1']:.4f} "
            f"best_round={best['best_round']} "
            f"best_test_acc={best['best_test_accuracy']:.4f}"
        )

        # Save continuously for safety.
        pd.DataFrame(metrics_rows).to_csv(args.output_dir / "metrics.csv", index=False)
        pd.DataFrame(client_metric_rows).to_csv(args.output_dir / "client_metrics.csv", index=False)

    return pd.DataFrame(metrics_rows), pd.DataFrame(client_metric_rows)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--exp", type=str, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split_seed", type=int, default=123)
    parser.add_argument("--datapath", type=str, default="./data")
    parser.add_argument("--result_root", type=str, default="./results")

    parser.add_argument("--datasets", type=str, default="BZR,PROTEINS,NCI1")
    parser.add_argument("--train_ratio", type=float, default=0.6)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--test_ratio", type=float, default=0.2)

    parser.add_argument("--num_rounds", type=int, default=100)
    parser.add_argument("--local_epoch", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=5e-4)

    parser.add_argument("--nlayer", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=32)

    # Official FedSSP structure encoding args
    parser.add_argument("--n_rw", type=int, default=16)
    parser.add_argument("--n_dg", type=int, default=16)
    parser.add_argument("--n_ones", type=int, default=16)
    parser.add_argument(
        "--type_init",
        type=str,
        default="rw_dg",
        choices=["rw", "dg", "rw_dg", "ones"],
    )

    # Official FedSSP PGPA / consensus args
    parser.add_argument("--momentum", type=float, default=0.5)
    parser.add_argument("--tau_weight", type=float, default=100.0)
    parser.add_argument("--head", type=int, default=4)

    parser.add_argument("--device", type=str, default="cuda:0")

    args = parser.parse_args()

    if not torch.cuda.is_available():
        args.device = "cpu"

    args.output_dir = Path(args.result_root) / f"{args.exp}_seed_{args.seed}"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    return args


def main():
    args = parse_args()
    set_seed(args.seed)

    print("=" * 80)
    print("FedSSP official-aligned BPN runner")
    print("=" * 80)
    for k, v in vars(args).items():
        if k != "output_dir":
            print(f"{k}: {v}")
    print(f"output_dir: {args.output_dir}")
    print("=" * 80)

    splited_data = prepare_bpn_data(args)
    clients, server = setup_fedssp_clients(splited_data, args)

    metrics, client_metrics = run_fedssp(args, clients, server)

    print("\nFinal grouped result:")
    last = metrics.iloc[-1]
    print(last[[
        "best_round",
        "best_test_accuracy",
        "best_test_macro_f1",
        "best_worst_test_accuracy",
        "curr_test_accuracy",
        "curr_test_macro_f1",
        "upload_params",
    ]])

    print(f"\nSaved metrics to: {args.output_dir / 'metrics.csv'}")
    print(f"Saved client metrics to: {args.output_dir / 'client_metrics.csv'}")


if __name__ == "__main__":
    main()