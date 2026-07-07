import os
import re
import glob
import csv
import numpy as np


def parse_file(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    result = {
        "file": os.path.basename(path),
        "best_round": None,
        "best_val_accuracy": None,
        "best_test_accuracy": None,
        "final_round": None,
        "final_val_accuracy": None,
        "final_test_accuracy": None,
        "final_client_accs": "",
        "final_worst_client": None,
        "final_client_mean": None,
        "final_client_std": None,
        "final_client_gap": None,
    }

    # best line
    best_matches = re.findall(
        r"best_round:\s*(\d+)\s*best_val_accuracy:\s*([0-9.]+)\s*best_test_accuracy:\s*([0-9.]+)",
        text
    )

    if best_matches:
        br, bv, bt = best_matches[-1]
        result["best_round"] = int(br)
        result["best_val_accuracy"] = float(bv)
        result["best_test_accuracy"] = float(bt)

    # current line
    curr_matches = re.findall(
        r"curr_round:\s*(\d+)\s*curr_val_accuracy:\s*([0-9.]+)\s*curr_test_accuracy:\s*([0-9.]+)",
        text
    )

    if curr_matches:
        cr, cv, ct = curr_matches[-1]
        result["final_round"] = int(cr)
        result["final_val_accuracy"] = float(cv)
        result["final_test_accuracy"] = float(ct)

    # last round client accuracies
    round_blocks = re.split(r"round #\s*", text)
    if len(round_blocks) > 1:
        last_block = round_blocks[-1]

        accs = re.findall(r"accuracy_test:\s*([0-9.]+)", last_block)
        accs = [float(x) for x in accs]

        if accs:
            arr = np.array(accs)
            result["final_client_accs"] = ";".join([f"{x:.4f}" for x in accs])
            result["final_worst_client"] = float(arr.min())
            result["final_client_mean"] = float(arr.mean())
            result["final_client_std"] = float(arr.std())
            result["final_client_gap"] = float(arr.max() - arr.min())

    return result


def main():
    files = []
    files.extend(glob.glob("outputs_main/*.txt"))
    files.extend(glob.glob("outputs_ablation/*.txt"))
    files.extend(glob.glob("output_*.txt"))

    rows = []
    for path in sorted(files):
        rows.append(parse_file(path))

    out_path = "summary_results.csv"
    fieldnames = [
        "file",
        "best_round",
        "best_val_accuracy",
        "best_test_accuracy",
        "final_round",
        "final_val_accuracy",
        "final_test_accuracy",
        "final_client_accs",
        "final_worst_client",
        "final_client_mean",
        "final_client_std",
        "final_client_gap",
    ]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()