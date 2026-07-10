#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Strict protocol-aligned FedSSP runner.

Fairness constraints:
  - use canonical split file
  - one dataset per client: BZR / PROTEINS / NCI1
  - same train/val/test graph indices as FedSLA rerun
  - same rounds/local epochs/lr/batch/hidden/layers/dropout
  - same best-round rule: mean val accuracy
  - same reported metrics: mean test acc, macro-f1, worst-client acc

This keeps official FedSSP modules:
  - SSP / Split_model
  - Client_GC
  - Server
  - proscess_loader
  - init_structure_encoding
"""

import argparse
import copy
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import OneHotDegree

from models import SSP, Split_model
from client import Client_GC
from server import Server
from training import proscess_loader
from utils import get_numGraphLabels, init_structure_encoding


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def count_shared_fedssp_params(model):
    total = 0
    for name, p in model.named_parameters():
        if p.requires_grad and ("encoder" in name) and ("atom" not in name):
            total += p.numel()
    if total == 0:
        total = count_params(model)
    return int(total)


def load_tu_dataset(datapath, name):
    root = os.path.join(datapath, "TUDataset")

    if name == "IMDB-BINARY":
        return TUDataset(root, name, pre_transform=OneHotDegree(135, cat=False))
    if name == "IMDB-MULTI":
        return TUDataset(root, name, pre_transform=OneHotDegree(88, cat=False))
    if "Letter" in name:
        return TUDataset(root, name, use_node_attr=True)

    return TUDataset(root, name)


def load_split_file(split_file):
    with open(split_file, "r", encoding="utf-8") as f:
        split_obj = json.load(f)

    clients = split_obj["clients"]
    return split_obj, clients


def subset_by_indices(dataset, indices):
    return [dataset[int(i)] for i in indices]


def prepare_data_from_split(args):
    split_obj, client_splits = load_split_file(args.split_file)

    print("=" * 80)
    print("Using canonical split")
    print(f"split_file: {args.split_file}")
    print(f"split_name: {split_obj.get('name')}")
    print(f"split_seed: {split_obj.get('seed')}")
    print("=" * 80)

    splited_data = {}

    for cs in client_splits:
        client_id = cs["client_id"]
        dataset_name = cs["dataset"]

        dataset = load_tu_dataset(args.datapath, dataset_name)

        if len(dataset) != int(cs["num_graphs"]):
            raise RuntimeError(
                f"Dataset size mismatch for {dataset_name}: "
                f"split file says {cs['num_graphs']}, loaded {len(dataset)}"
            )

        graphs_train = subset_by_indices(dataset, cs["train_idx"])
        graphs_val = subset_by_indices(dataset, cs["val_idx"])
        graphs_test = subset_by_indices(dataset, cs["test_idx"])

        graphs_train = init_structure_encoding(args, gs=graphs_train, type_init=args.type_init)
        graphs_val = init_structure_encoding(args, gs=graphs_val, type_init=args.type_init)
        graphs_test = init_structure_encoding(args, gs=graphs_test, type_init=args.type_init)

        dataloader_train = DataLoader(graphs_train, batch_size=args.batch_size, shuffle=True)
        dataloader_val = DataLoader(graphs_val, batch_size=args.batch_size, shuffle=False)
        dataloader_test = DataLoader(graphs_test, batch_size=args.batch_size, shuffle=False)

        num_node_features = graphs_train[0].num_node_features
        num_graph_labels = get_numGraphLabels(graphs_train)

        splited_data[dataset_name] = (
            {
                "train": dataloader_train,
                "val": dataloader_val,
                "test": dataloader_test,
            },
            num_node_features,
            num_graph_labels,
            len(graphs_train),
            len(graphs_val),
            len(graphs_test),
            client_id,
        )

        print(
            f"client={client_id} dataset={dataset_name} "
            f"train/val/test={len(graphs_train)}/{len(graphs_val)}/{len(graphs_test)} "
            f"node_dim={num_node_features} labels={num_graph_labels}"
        )

    return splited_data


def setup_clients(splited_data, args):
    clients = []

    # keep original order BZR, PROTEINS, NCI1 from split file
    items = sorted(splited_data.items(), key=lambda kv: kv[1][-1])

    for dataset_name, pack in items:
        dataloaders, num_node_features, num_graph_labels, train_size, val_size, test_size, client_id = pack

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

        head = former.fc
        former.fc = nn.Identity()
        model = Split_model(former, head).to(args.device)

        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

        client = Client_GC(
            copy.deepcopy(model),
            client_id,
            dataset_name,
            train_size,
            dataloaders,
            optimizer,
            args,
        )

        client.val_size = val_size
        client.test_size = test_size
        clients.append(client)

    server_model = copy.deepcopy(clients[0].model)
    server = Server(server_model, args.device)

    return clients, server


def eval_client_split(client, split_name, device):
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
    y_true, y_pred = [], []

    with torch.no_grad():
        for e, u, g, length, label, num_graphs in batches:
            e = e.to(device)
            u = u.to(device)
            g = g.to(device)
            length = length.to(device)
            label = label.to(device)

            x = g.ndata["feat"].to(device)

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


def evaluate_all(clients, device):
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


def run(args, clients, server):
    device = torch.device(args.device)

    print("Preprocessing train/val/test loaders by official FedSSP routine...")
    for client in clients:
        dataloaders = client.dataLoader
        client.train_preprocessed_batches = proscess_loader(dataloaders["train"], device)
        client.val_preprocessed_batches = proscess_loader(dataloaders["val"], device)
        client.test_preprocessed_batches = proscess_loader(dataloaders["test"], device)

    server.clients = clients
    server.selected_clients = clients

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

    for round_id in range(args.num_rounds):
        if round_id == 0:
            selected_clients = clients
        else:
            selected_clients = server.randomSample_clients(clients, 1.0)

        server.selected_clients = selected_clients
        server.clients = clients

        for client in selected_clients:
            client.local_train(args.local_epoch)

        if round_id != 0:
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

        summary, client_rows = evaluate_all(clients, device)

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

        pd.DataFrame(metrics_rows).to_csv(args.output_dir / "metrics.csv", index=False)
        pd.DataFrame(client_metric_rows).to_csv(args.output_dir / "client_metrics.csv", index=False)

        print(
            f"round # {round_id:03d} | "
            f"val_acc={summary['curr_val_accuracy']:.4f} "
            f"test_acc={summary['curr_test_accuracy']:.4f} "
            f"test_f1={summary['curr_test_macro_f1']:.4f} "
            f"worst={summary['worst_test_accuracy']:.4f} "
            f"best_round={best['best_round']} "
            f"best_test_acc={best['best_test_accuracy']:.4f}"
        )


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--exp", type=str, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split_file", type=str, required=True)
    parser.add_argument("--datapath", type=str, default="./data")
    parser.add_argument("--result_root", type=str, default="./results")

    parser.add_argument("--num_rounds", type=int, default=100)
    parser.add_argument("--local_epoch", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0005)

    parser.add_argument("--nlayer", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=32)

    parser.add_argument("--n_rw", type=int, default=16)
    parser.add_argument("--n_dg", type=int, default=16)
    parser.add_argument("--n_ones", type=int, default=16)
    parser.add_argument(
        "--type_init",
        type=str,
        default="rw_dg",
        choices=["rw", "dg", "rw_dg", "ones"],
    )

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
    print("FedSSP strict protocol-aligned runner")
    print("=" * 80)
    for k, v in vars(args).items():
        if k != "output_dir":
            print(f"{k}: {v}")
    print(f"output_dir: {args.output_dir}")
    print("=" * 80)

    splited_data = prepare_data_from_split(args)
    clients, server = setup_clients(splited_data, args)
    run(args, clients, server)

    print(f"Saved metrics: {args.output_dir / 'metrics.csv'}")
    print(f"Saved client metrics: {args.output_dir / 'client_metrics.csv'}")


if __name__ == "__main__":
    main()