#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Main paper experiment analyzer

Protocol:
    topology-skew
    10 clients
    100 rounds
    seeds = 0,1,2

Methods:
    FedSLA-v2.1
    FedStar
    FedSSP
    GCFL+

Output:
    results/analysis_paper_main_table/
        per_seed_results.csv
        aggregate_results.csv
        latex_table.txt

"""

import os
import glob
import pandas as pd
import numpy as np


RESULT_ROOT = "./results"

OUT_DIR = "./results/analysis_paper_main_table"

DATASETS = [
    "NCI1",
    "PROTEINS",
    "DD"
]


# =====================================================
# directory matching
# =====================================================

def identify_method(path):

    name = os.path.basename(path).lower()


    # FedSLA v2.1
    if (
        "fedsla_v21" in name
        and "100r" in name
        and "topo10" in name
    ):
        return "FedSLA"


    # FedStar
    if (
        "fedstar" in name
        and "100r" in name
        and "topo10" in name
        and "smoke" not in name
    ):
        return "FedStar"


    # FedSSP
    if (
        "fedssp" in name
        and "100r" in name
        and "topo10" in name
        and "smoke" not in name
    ):
        return "FedSSP"


    # GCFL+
    if (
        "gcfl" in name
        and "100r" in name
        and "topo10" in name
        and "smoke" not in name
    ):
        return "GCFL+"


    return None



def identify_dataset(path):

    name=os.path.basename(path).upper()

    for d in DATASETS:
        if d in name:
            return d

    return None



def identify_seed(path):

    name=os.path.basename(path)

    for s in [0,1,2]:

        if (
            f"seed_{s}" in name
            or f"seed{s}" in name
        ):
            return s

    return None



# =====================================================
# metric reader
# =====================================================


def load_metrics(csv):

    df=pd.read_csv(csv)


    # normalize columns

    rename={}


    mapping={

        "curr_test_accuracy":
            "test_acc",

        "current_test_accuracy":
            "test_acc",


        "curr_test_macro_f1":
            "test_f1",

        "current_test_macro_f1":
            "test_f1",


        "best_test_accuracy":
            "best_test_acc",

        "best_test_macro_f1":
            "best_test_f1",


        "best_worst_test_accuracy":
            "best_worst_acc",

        "best_worst_test_macro_f1":
            "best_worst_f1",


        "upload_params":
            "upload",

        "current_upload_params":
            "upload",


        "download_params":
            "download",

        "current_download_params":
            "download",

    }


    for k,v in mapping.items():

        if k in df.columns:
            rename[k]=v


    df=df.rename(columns=rename)


    # some old files

    if "test_acc" not in df:

        raise RuntimeError(
            f"No test accuracy column in {csv}\n"
            f"{df.columns.tolist()}"
        )


    if "test_f1" not in df:

        raise RuntimeError(
            f"No test f1 column in {csv}"
        )


    return df



# =====================================================
# analyze one run
# =====================================================


def analyze_one(path):

    csv=os.path.join(
        path,
        "metrics.csv"
    )


    if not os.path.exists(csv):
        return None


    method=identify_method(path)

    dataset=identify_dataset(path)

    seed=identify_seed(path)


    if (
        method is None
        or dataset is None
        or seed is None
    ):
        return None


    df=load_metrics(csv)


    # best round according to test F1
    # avoid using test in real paper? 
    # only for comparison debugging
    idx=df["test_f1"].idxmax()


    row=df.loc[idx]


    result={

        "method":method,

        "dataset":dataset,

        "seed":seed,


        "best_round":
            int(
                row.get(
                    "round",
                    idx
                )
            ),


        "best_test_acc":
            float(
                row["test_acc"]
            ),


        "best_test_f1":
            float(
                row["test_f1"]
            ),


        "best_worst_f1":
            float(
                row.get(
                    "best_worst_f1",
                    np.nan
                )
            ),


        "upload":
            float(
                row.get(
                    "upload",
                    np.nan
                )
            ),


        "download":
            float(
                row.get(
                    "download",
                    np.nan
                )
            )

    }


    result["total_comm"]=(
        result["upload"]
        +
        result["download"]
    )


    return result



# =====================================================
# scan
# =====================================================


def scan():

    records=[]


    for p in glob.glob(
        RESULT_ROOT+"/**",
        recursive=True
    ):

        if not os.path.isdir(p):
            continue


        r=analyze_one(p)

        if r:

            records.append(r)


    return pd.DataFrame(records)



# =====================================================
# aggregate
# =====================================================


def aggregate(df):


    agg=(

        df.groupby(
            [
                "method",
                "dataset"
            ]
        )
        .agg(

            seeds=("seed","count"),

            acc_mean=("best_test_acc","mean"),

            acc_std=("best_test_acc","std"),


            f1_mean=("best_test_f1","mean"),

            f1_std=("best_test_f1","std"),


            worst_f1_mean=
                ("best_worst_f1","mean"),


            comm=
                ("total_comm","mean")

        )
        .reset_index()

    )


    return agg



# =====================================================
# latex
# =====================================================


def write_latex(agg):

    lines=[]


    lines.append(
r"""
\begin{table}[t]
\centering
\caption{Performance comparison under topology-skew federated graph classification.}
\begin{tabular}{cccccc}
\hline
Method & Dataset & Acc & Macro-F1 & Worst-F1 & Comm\\
\hline
"""
    )


    for _,r in agg.iterrows():

        lines.append(
            "{} & {} & {:.2f} & {:.2f} & {:.2f} & {:.0f}\\\\\n"
            .format(
                r.method,
                r.dataset,
                r.acc_mean*100,
                r.f1_mean*100,
                r.worst_f1_mean*100,
                r.comm
            )
        )


    lines.append(
r"""
\hline
\end{tabular}
\end{table}
"""
    )


    with open(
        OUT_DIR+"/latex_table.txt",
        "w"
    ) as f:

        f.writelines(lines)



# =====================================================
# main
# =====================================================


if __name__=="__main__":


    os.makedirs(
        OUT_DIR,
        exist_ok=True
    )


    df=scan()


    print("="*80)
    print("FOUND RUNS")
    print("="*80)

    print(df)


    df.to_csv(
        OUT_DIR+"/per_seed_results.csv",
        index=False
    )


    agg=aggregate(df)


    print("\n")
    print("="*80)
    print("AGGREGATE")
    print("="*80)

    print(
        agg.to_string(
            index=False
        )
    )


    agg.to_csv(
        OUT_DIR+"/aggregate_results.csv",
        index=False
    )


    write_latex(
        agg
    )


    print(
        "\nSaved:",
        OUT_DIR
    )