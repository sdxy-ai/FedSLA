import csv
import glob
import statistics as stats

METHODS = {
    "Local-GIN": "main_bpn_local_gin",
    "FedAvg-GIN": "main_bpn_fedavg_gin",
    "FedProx-GIN": "main_bpn_fedprox_gin_mu1e1",
    "Global-Cheb": "main_bpn_global_cheb_k7",
    "Spatial-LoRA-GIN": "main_bpn_spatial_lora_gin_r1",
    "FedSSP-OpenFGL": "main_bpn_fedssp_full_fix",
    "FedSLA": "main_bpn_fedsla_r1_k7",
}

def f(x):
    try:
        return float(x)
    except Exception:
        return None

def mean_std(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "NA"
    if len(xs) == 1:
        return f"{xs[0]:.4f}"
    return f"{stats.mean(xs):.4f} ± {stats.stdev(xs):.4f}"

def select_best(rows):
    last = rows[-1]
    if "best_test_accuracy" in last and last.get("best_test_accuracy", "") != "":
        return {
            "acc": f(last.get("best_test_accuracy")),
            "f1": f(last.get("best_test_macro_f1")),
            "worst": f(last.get("best_worst_test_accuracy")),
        }

    best = max(
        rows,
        key=lambda r: f(r.get("current_val_accuracy")) if f(r.get("current_val_accuracy")) is not None else -1e9,
    )
    return {
        "acc": f(best.get("current_test_accuracy")),
        "f1": f(best.get("current_test_macro_f1")),
        "worst": f(best.get("current_worst_test_accuracy")),
    }

print("| Method | Best Test Acc | Best Macro-F1 | Best Worst Acc | Upload Params | Local Params |")
print("|---|---:|---:|---:|---:|---:|")

for method, exp in METHODS.items():
    paths = sorted(glob.glob(f"results/{exp}_seed_*/metrics.csv"))

    accs, f1s, worsts, uploads, locals_ = [], [], [], [], []

    for path in paths:
        with open(path, newline="") as fobj:
            rows = list(csv.DictReader(fobj))

        if not rows:
            continue

        best = select_best(rows)
        last = rows[-1]

        accs.append(best["acc"])
        f1s.append(best["f1"])
        worsts.append(best["worst"])
        uploads.append(f(last.get("current_upload_params")))
        locals_.append(f(last.get("current_adapter_params_avg")))

    print(
        f"| {method} | "
        f"{mean_std(accs)} | "
        f"{mean_std(f1s)} | "
        f"{mean_std(worsts)} | "
        f"{mean_std(uploads)} | "
        f"{mean_std(locals_)} |"
    )