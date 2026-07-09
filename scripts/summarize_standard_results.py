import csv
import glob
import statistics as stats


SETTINGS = ["bpn", "sm3a", "sm3b", "sm7"]

METHODS = {
    "Local-GIN": "main_{tag}_local_gin",
    "FedAvg-GIN": "main_{tag}_fedavg_gin",
    "FedProx-GIN": "main_{tag}_fedprox_gin_mu1e1",
    "Global-Cheb": "main_{tag}_global_cheb_k7",
    "Spatial-LoRA-GIN": "main_{tag}_spatial_lora_gin_r1",
    "FedSSP-OpenFGL": "main_{tag}_fedssp_full",
    "FedSLA": "main_{tag}_fedsla_r1_k7",
}


def to_float(x):
    try:
        return float(x)
    except Exception:
        return None


def mean_std(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) == 0:
        return "NA"
    if len(xs) == 1:
        return f"{xs[0]:.4f}"
    return f"{stats.mean(xs):.4f} ± {stats.stdev(xs):.4f}"


for tag in SETTINGS:
    print("\n" + "#" * 100)
    print(f"Setting: {tag}")
    print("#" * 100)

    print(
        "| Method | Best Test Acc | Best Macro-F1 | Best Worst Acc | Upload Params | Local Params |"
    )
    print(
        "|---|---:|---:|---:|---:|---:|"
    )

    for method, exp_tpl in METHODS.items():
        exp = exp_tpl.format(tag=tag)
        paths = sorted(glob.glob(f"results/{exp}_seed_*/metrics.csv"))

        accs = []
        f1s = []
        worsts = []
        uploads = []
        adapters = []

        for path in paths:
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))

            if len(rows) == 0:
                continue

            row = rows[-1]

            accs.append(to_float(row.get("best_test_accuracy")))
            f1s.append(to_float(row.get("best_test_macro_f1")))
            worsts.append(to_float(row.get("best_worst_test_accuracy")))
            uploads.append(to_float(row.get("current_upload_params")))
            adapters.append(to_float(row.get("current_adapter_params_avg")))

        print(
            f"| {method} | "
            f"{mean_std(accs)} | "
            f"{mean_std(f1s)} | "
            f"{mean_std(worsts)} | "
            f"{mean_std(uploads)} | "
            f"{mean_std(adapters)} |"
        )