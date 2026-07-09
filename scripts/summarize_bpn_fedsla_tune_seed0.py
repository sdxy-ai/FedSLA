import csv
import glob
import os

EXPS = [
    "main_bpn_global_cheb_k7",
    "main_bpn_fedsla_r1_k7",
    "tune_bpn_fedsla_r1_k5_alpha1_reg1e4",
    "tune_bpn_fedsla_r2_k7_alpha1_reg1e4",
    "tune_bpn_fedsla_r4_k7_alpha1_reg1e4",
    "tune_bpn_fedsla_r2_k5_alpha1_reg1e4",
    "tune_bpn_fedsla_r1_k7_alpha05_reg1e4",
    "tune_bpn_fedsla_r2_k7_alpha05_reg1e4",
    "tune_bpn_fedsla_r1_k7_alpha1_reg1e3",
    "tune_bpn_fedsla_r2_k7_alpha1_reg1e3",
]

def f(x):
    try:
        return float(x)
    except Exception:
        return None

def best_row(rows):
    last = rows[-1]
    if "best_test_accuracy" in last and last.get("best_test_accuracy", "") != "":
        return last

    return max(
        rows,
        key=lambda r: f(r.get("current_val_accuracy")) if f(r.get("current_val_accuracy")) is not None else -1e9,
    )

print("| Exp | Best Round | Best Acc | Best F1 | Best Worst Acc | Upload | Adapter Params |")
print("|---|---:|---:|---:|---:|---:|---:|")

for exp in EXPS:
    path = f"results/{exp}_seed_0/metrics.csv"
    if not os.path.exists(path):
        print(f"| {exp} | MISSING | NA | NA | NA | NA | NA |")
        continue

    with open(path, newline="") as fobj:
        rows = list(csv.DictReader(fobj))

    row = best_row(rows)
    last = rows[-1]

    if "best_test_accuracy" in row:
        br = row.get("best_round")
        acc = row.get("best_test_accuracy")
        f1 = row.get("best_test_macro_f1")
        worst = row.get("best_worst_test_accuracy")
    else:
        br = row.get("current_round")
        acc = row.get("current_test_accuracy")
        f1 = row.get("current_test_macro_f1")
        worst = row.get("current_worst_test_accuracy")

    print(
        f"| {exp} | {br} | "
        f"{float(acc):.4f} | {float(f1):.4f} | {float(worst):.4f} | "
        f"{float(last.get('current_upload_params', 0)):.0f} | "
        f"{float(last.get('current_adapter_params_avg', 0)):.0f} |"
    )