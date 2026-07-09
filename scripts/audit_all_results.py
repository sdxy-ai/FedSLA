import csv
import glob
import hashlib
import os
import re
from collections import defaultdict


RESULT_ROOT = "results"
LOG_ROOT = "logs"

KEY_METRICS = [
    "current_val_accuracy",
    "current_test_accuracy",
    "current_worst_test_accuracy",
    "current_std_test_accuracy",
    "current_val_macro_f1",
    "current_test_macro_f1",
    "current_worst_test_macro_f1",
    "current_std_test_macro_f1",
    "best_val_accuracy",
    "best_test_accuracy",
    "best_worst_test_accuracy",
    "best_test_macro_f1",
    "current_upload_params",
    "current_download_params",
    "current_total_comm_params",
    "current_adapter_params_avg",
    "current_adapter_params_total",
]


def safe_float(x, default=None):
    try:
        return float(x)
    except Exception:
        return default


def safe_int(x, default=None):
    try:
        return int(float(x))
    except Exception:
        return default


def get_seed(exp_name):
    m = re.search(r"_seed_(\d+)$", exp_name)
    if m:
        return int(m.group(1))
    return None


def get_round(row):
    if "current_round" in row:
        return safe_int(row.get("current_round"), -1)
    if "round" in row:
        return safe_int(row.get("round"), -1)
    return -1


def signature_rows(rows, keys):
    parts = []
    for row in rows:
        vals = []
        for k in keys:
            vals.append(str(row.get(k, "")))
        parts.append("|".join(vals))
    s = "\n".join(parts)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def signature_last_row(row, keys):
    vals = [str(row.get(k, "")) for k in keys]
    return hashlib.sha1("|".join(vals).encode("utf-8")).hexdigest()


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def analyze_client_metrics(client_path):
    if not os.path.exists(client_path):
        return {
            "client_metric_exists": False,
            "client_last_avg_macro_f1": None,
            "client_last_worst_macro_f1": None,
            "client_last_worst_acc": None,
            "client_collapse_clients": "",
        }

    rows = read_csv(client_path)

    if not rows:
        return {
            "client_metric_exists": False,
            "client_last_avg_macro_f1": None,
            "client_last_worst_macro_f1": None,
            "client_last_worst_acc": None,
            "client_collapse_clients": "",
        }

    last_round = max(get_round(r) for r in rows)
    last_rows = [r for r in rows if get_round(r) == last_round]

    test_f1s = [safe_float(r.get("test_macro_f1")) for r in last_rows]
    test_accs = [safe_float(r.get("test_accuracy")) for r in last_rows]

    test_f1s = [x for x in test_f1s if x is not None]
    test_accs = [x for x in test_accs if x is not None]

    collapse_clients = []

    for r in last_rows:
        cid = r.get("client_id", "")
        f1 = safe_float(r.get("test_macro_f1"))
        acc = safe_float(r.get("test_accuracy"))

        # 二分类多数类预测常见 macro-F1 约为 0.333。
        if f1 is not None and f1 <= 0.34:
            collapse_clients.append(str(cid))

        # accuracy 很高但 macro-F1 很低，也可能是类别塌缩。
        if f1 is not None and acc is not None:
            if acc >= 0.70 and f1 <= 0.45:
                collapse_clients.append(str(cid))

    return {
        "client_metric_exists": True,
        "client_last_avg_macro_f1": sum(test_f1s) / len(test_f1s) if test_f1s else None,
        "client_last_worst_macro_f1": min(test_f1s) if test_f1s else None,
        "client_last_worst_acc": min(test_accs) if test_accs else None,
        "client_collapse_clients": ";".join(sorted(set(collapse_clients))),
    }


def main():
    metric_paths = sorted(glob.glob(os.path.join(RESULT_ROOT, "*", "metrics.csv")))

    summary_rows = []
    seq_sig_groups = defaultdict(list)
    last_sig_groups = defaultdict(list)

    for metric_path in metric_paths:
        exp_dir = os.path.dirname(metric_path)
        exp_name = os.path.basename(exp_dir)
        client_path = os.path.join(exp_dir, "client_metrics.csv")

        rows = read_csv(metric_path)

        if not rows:
            continue

        last = rows[-1]
        num_rows = len(rows)
        last_round = get_round(last)

        seq_sig = signature_rows(rows, [
            "current_val_accuracy",
            "current_test_accuracy",
            "current_test_macro_f1",
            "best_test_accuracy",
            "best_test_macro_f1",
        ])
        last_sig = signature_last_row(last, KEY_METRICS)

        seq_sig_groups[seq_sig].append(exp_name)
        last_sig_groups[last_sig].append(exp_name)

        last20 = rows[-20:] if len(rows) >= 20 else rows

        last20_metric_tuples = []
        for r in last20:
            last20_metric_tuples.append((
                round(safe_float(r.get("current_test_accuracy"), -999), 6),
                round(safe_float(r.get("current_test_macro_f1"), -999), 6),
                round(safe_float(r.get("current_worst_test_accuracy"), -999), 6),
            ))

        last20_unique = len(set(last20_metric_tuples))

        acc_values = [
            safe_float(r.get("current_test_accuracy"))
            for r in last20
            if safe_float(r.get("current_test_accuracy")) is not None
        ]

        f1_values = [
            safe_float(r.get("current_test_macro_f1"))
            for r in last20
            if safe_float(r.get("current_test_macro_f1")) is not None
        ]

        acc_range_last20 = max(acc_values) - min(acc_values) if acc_values else None
        f1_range_last20 = max(f1_values) - min(f1_values) if f1_values else None

        flags = []

        if last_round < 99 and "smoke" not in exp_name and "debug" not in exp_name:
            flags.append("INCOMPLETE_LT_100")

        if last20_unique <= 2 and num_rows >= 20:
            flags.append("PLATEAU_LAST20")

        if acc_range_last20 is not None and acc_range_last20 < 1e-6 and num_rows >= 20:
            flags.append("ACC_CONSTANT_LAST20")

        if f1_range_last20 is not None and f1_range_last20 < 1e-6 and num_rows >= 20:
            flags.append("F1_CONSTANT_LAST20")

        best_f1 = safe_float(last.get("best_test_macro_f1"))
        best_acc = safe_float(last.get("best_test_accuracy"))

        if best_f1 is not None and best_f1 <= 0.36:
            flags.append("LOW_BEST_MACRO_F1")

        if best_acc is not None and best_acc <= 0.55:
            flags.append("LOW_BEST_ACC")

        client_stats = analyze_client_metrics(client_path)

        if client_stats["client_collapse_clients"]:
            flags.append("CLIENT_COLLAPSE_PROXY")

        row = {
            "exp_name": exp_name,
            "seed": get_seed(exp_name),
            "num_rows": num_rows,
            "last_round": last_round,
            "best_round": last.get("best_round", ""),
            "last_val_acc": last.get("current_val_accuracy", ""),
            "last_test_acc": last.get("current_test_accuracy", ""),
            "last_test_f1": last.get("current_test_macro_f1", ""),
            "best_val_acc": last.get("best_val_accuracy", ""),
            "best_test_acc": last.get("best_test_accuracy", ""),
            "best_test_f1": last.get("best_test_macro_f1", ""),
            "best_worst_acc": last.get("best_worst_test_accuracy", ""),
            "upload_params": last.get("current_upload_params", ""),
            "download_params": last.get("current_download_params", ""),
            "local_params": last.get("current_adapter_params_avg", ""),
            "last20_unique_metric_tuples": last20_unique,
            "acc_range_last20": acc_range_last20,
            "f1_range_last20": f1_range_last20,
            "client_last_avg_macro_f1": client_stats["client_last_avg_macro_f1"],
            "client_last_worst_macro_f1": client_stats["client_last_worst_macro_f1"],
            "client_last_worst_acc": client_stats["client_last_worst_acc"],
            "client_collapse_clients": client_stats["client_collapse_clients"],
            "flags": ";".join(flags),
        }

        summary_rows.append(row)

    # 写 summary
    summary_path = "audit_summary.csv"
    fieldnames = [
        "exp_name",
        "seed",
        "num_rows",
        "last_round",
        "best_round",
        "last_val_acc",
        "last_test_acc",
        "last_test_f1",
        "best_val_acc",
        "best_test_acc",
        "best_test_f1",
        "best_worst_acc",
        "upload_params",
        "download_params",
        "local_params",
        "last20_unique_metric_tuples",
        "acc_range_last20",
        "f1_range_last20",
        "client_last_avg_macro_f1",
        "client_last_worst_macro_f1",
        "client_last_worst_acc",
        "client_collapse_clients",
        "flags",
    ]

    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    # 写 flags
    with open("flags.txt", "w") as f:
        for row in summary_rows:
            if row["flags"]:
                f.write("=" * 100 + "\n")
                f.write(f"{row['exp_name']}\n")
                f.write(f"flags: {row['flags']}\n")
                f.write(
                    f"best_acc={row['best_test_acc']} "
                    f"best_f1={row['best_test_f1']} "
                    f"best_worst={row['best_worst_acc']} "
                    f"last20_unique={row['last20_unique_metric_tuples']}\n"
                )
                f.write(
                    f"client_collapse_clients={row['client_collapse_clients']} "
                    f"client_worst_f1={row['client_last_worst_macro_f1']}\n"
                )

    # 写 duplicates
    with open("duplicates.txt", "w") as f:
        f.write("# Duplicate full metric sequences\n\n")
        for sig, exps in seq_sig_groups.items():
            if len(exps) > 1:
                f.write("=" * 100 + "\n")
                f.write(f"same_sequence_count={len(exps)}\n")
                for e in exps:
                    f.write(f"{e}\n")

        f.write("\n\n# Duplicate last-row metric signatures\n\n")
        for sig, exps in last_sig_groups.items():
            if len(exps) > 1:
                f.write("=" * 100 + "\n")
                f.write(f"same_last_row_count={len(exps)}\n")
                for e in exps:
                    f.write(f"{e}\n")

    print("Saved:")
    print("  audit_summary.csv")
    print("  flags.txt")
    print("  duplicates.txt")
    print(f"Scanned {len(metric_paths)} metrics files.")


if __name__ == "__main__":
    main()