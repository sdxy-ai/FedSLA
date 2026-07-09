import csv
import os
import shutil
import tarfile


OUT_DIR = "flagged_results_for_review"
SUMMARY = "audit_summary.csv"

if os.path.exists(OUT_DIR):
    shutil.rmtree(OUT_DIR)

os.makedirs(OUT_DIR, exist_ok=True)

with open(SUMMARY, newline="") as f:
    rows = list(csv.DictReader(f))

flagged = [r for r in rows if r.get("flags")]

for r in flagged:
    exp = r["exp_name"]
    src_dir = os.path.join("results", exp)
    dst_dir = os.path.join(OUT_DIR, exp)

    if not os.path.exists(src_dir):
        continue

    os.makedirs(dst_dir, exist_ok=True)

    for fname in ["metrics.csv", "client_metrics.csv", "spectral_summary.csv"]:
        src = os.path.join(src_dir, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dst_dir, fname))

    # 尝试复制对应 log
    log_patterns = [
        os.path.join("logs", f"{exp}.log"),
        os.path.join("logs", f"{exp.replace('_seed_', '_seed_')}.log"),
    ]

    for lp in log_patterns:
        if os.path.exists(lp):
            shutil.copy2(lp, os.path.join(dst_dir, os.path.basename(lp)))

with tarfile.open("flagged_results_for_review.tar.gz", "w:gz") as tar:
    tar.add(OUT_DIR, arcname=os.path.basename(OUT_DIR))

print(f"Packed {len(flagged)} flagged experiments.")
print("Saved: flagged_results_for_review.tar.gz")