import csv
import glob
import os

SETTINGS = ["bpn", "sm3a", "sm3b", "sm7"]
SEEDS = [0, 1, 2]

METHODS = {
    "Local-GIN": "main_{tag}_local_gin",
    "FedAvg-GIN": "main_{tag}_fedavg_gin",
    "FedProx-GIN": "main_{tag}_fedprox_gin_mu1e1",
    "Global-Cheb": "main_{tag}_global_cheb_k7",
    "Spatial-LoRA-GIN": "main_{tag}_spatial_lora_gin_r1",
    "FedSSP-OpenFGL": "main_{tag}_fedssp_full_fix",
    "FedSLA": "main_{tag}_fedsla_r1_k7",
}

def last_round(path):
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    row = rows[-1]
    if "current_round" in row:
        return int(float(row["current_round"]))
    if "round" in row:
        return int(float(row["round"]))
    return len(rows) - 1

for tag in SETTINGS:
    print("\n" + "=" * 80)
    print(f"Setting: {tag}")
    print("=" * 80)

    for method, tpl in METHODS.items():
        exp = tpl.format(tag=tag)
        for seed in SEEDS:
            path = f"results/{exp}_seed_{seed}/metrics.csv"
            r = last_round(path)
            status = "DONE" if r is not None and r >= 99 else "MISSING/INCOMPLETE"
            print(f"{status:18s} {tag:5s} seed={seed} {method:18s} round={r} path={path}")