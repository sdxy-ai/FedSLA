import csv
import os

EXPS = [
    "quick_topo_proteins5_global_cheb_k7",
    "debug_topo_proteins5_fedsla_alpha0_k7",
    "debug_topo_proteins5_fedsla_r1_k7_alpha01",
    "debug_topo_proteins5_fedsla_r1_k7_alpha025",
    "quick_topo_proteins5_fedsla_r1_k7",

    "quick_topo_nci15_global_cheb_k7",
    "debug_topo_nci15_fedsla_alpha0_k7",
    "debug_topo_nci15_fedsla_r1_k7_alpha01",
    "debug_topo_nci15_fedsla_r1_k7_alpha025",
    "quick_topo_nci15_fedsla_r1_k7",
]

def f(x):
    try:
        return float(x)
    except Exception:
        return None

print("| Exp | Best Round | Best Acc | Best Macro-F1 | Best Worst Acc | Upload | Adapter Params |")
print("|---|---:|---:|---:|---:|---:|---:|")

for exp in EXPS:
    path = f"results/{exp}_seed_0/metrics.csv"

    if not os.path.exists(path):
        print(f"| {exp} | MISSING | NA | NA | NA | NA | NA |")
        continue

    with open(path, newline="") as fobj:
        rows = list(csv.DictReader(fobj))

    last = rows[-1]

    if "best_test_accuracy" in last and last.get("best_test_accuracy", "") != "":
        br = last.get("best_round")
        acc = last.get("best_test_accuracy")
        f1 = last.get("best_test_macro_f1")
        worst = last.get("best_worst_test_accuracy")
    else:
        best = max(
            rows,
            key=lambda r: f(r.get("current_val_accuracy")) if f(r.get("current_val_accuracy")) is not None else -1e9,
        )
        br = best.get("current_round")
        acc = best.get("current_test_accuracy")
        f1 = best.get("current_test_macro_f1")
        worst = best.get("current_worst_test_accuracy")

    print(
        f"| {exp} | {br} | "
        f"{float(acc):.4f} | {float(f1):.4f} | {float(worst):.4f} | "
        f"{float(last.get('current_upload_params', 0)):.0f} | "
        f"{float(last.get('current_adapter_params_avg', 0)):.0f} |"
    )