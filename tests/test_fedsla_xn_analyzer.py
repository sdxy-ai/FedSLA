from pathlib import Path
import subprocess
import tempfile

import pandas as pd


with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    methods = {
        "local": [0.50, 0.51, 0.49],
        "shared": [0.53, 0.54, 0.52],
        "oracle": [0.60, 0.61, 0.59],
        "rc": [0.58, 0.59, 0.57],
    }
    homophily = [0.8, 0.4, 0.2]
    for method, scores in methods.items():
        directory = root / f"xn_audit_webkb3_{method}_30r_seed_0"
        directory.mkdir()
        pd.DataFrame(
            {
                "round": [0, 1],
                "mean_val_macro_f1": [0.4, 0.5],
                "mean_test_macro_f1": [sum(scores) / 3 - 0.01, sum(scores) / 3],
                "worst_test_macro_f1": [min(scores) - 0.01, min(scores)],
                "mean_hetero_test_macro_f1": [0.4, 0.5],
                "mean_homo_test_macro_f1": [0.4, 0.5],
                "activation_rate": [0.0, 0.67 if method == "rc" else 1.0],
                "negative_transfer_rate": [0.0, 0.0],
            }
        ).to_csv(directory / "metrics.csv", index=False)
        rows = []
        for client_id, score in enumerate(scores):
            rows.append(
                {
                    "round": 1,
                    "client_id": client_id,
                    "dataset": ["Texas", "Cornell", "Wisconsin"][client_id],
                    "method": method,
                    "homophily": homophily[client_id],
                    "heterophily": 1 - homophily[client_id],
                    "label_high_frequency_ratio": 1 - homophily[client_id],
                    "selected_rank": 2 if method in {"oracle", "rc"} else 0,
                    "selected_gamma": (1 - homophily[client_id]) if method == "oracle" else 0.5,
                    "effective_adapter_params": 100 if method in {"oracle", "rc"} else 0,
                    "val_macro_f1": score,
                    "test_macro_f1": score,
                    "test_macro_f1_gain": 0.02 if method == "rc" else 0.0,
                }
            )
        pd.DataFrame(rows).to_csv(directory / "client_metrics.csv", index=False)

    output = root / "analysis"
    subprocess.run(
        [
            "python",
            "scripts/analyze_fedsla_xn.py",
            str(root / "xn_audit_*"),
            "--output-dir",
            str(output),
            "--min-shared-vs-local",
            "0.01",
            "--min-overall-headroom",
            "0.03",
            "--min-hetero-headroom",
            "0.03",
            "--min-positive-client-rate",
            "0.60",
            "--min-predictive-spearman",
            "0.30",
            "--min-rc-recovery-fraction",
            "0.40",
        ],
        check=True,
    )
    decision = pd.read_csv(output / "xn_go_nogo.csv").iloc[0]["decision"]
    assert decision == "PROCEED_FEDSLA_XN_Q2", decision
print("PASS: FedSLA-XN analyzer")
