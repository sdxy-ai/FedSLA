#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Main comparison analysis for FedSLA v2.1 vs GCFL+ vs FedStar vs FedSSP

Compatible with:
FedSLA v2.1:
 current_val_accuracy
 current_test_accuracy
 current_test_macro_f1
 best_test_macro_f1

FedSSP official:
 curr_val_accuracy
 curr_test_accuracy
 curr_test_macro_f1
 best_test_macro_f1
"""

import os
import glob
import pandas as pd
import numpy as np


RESULT_ROOT = "results"


# ============================================================
# Experiment paths
# ============================================================

METHODS = {

    "FedSLA-v2.1": [
        "topo10_fedsla_v21_full_100r_*"
    ],

    "FedSSP": [
        "topo10_fedssp_strict_*_fedssp_100r_seed_*"
    ],

    "FedStar": [
        "topo10_fedstar_*"
    ],

    "GCFL+": [
        "*gcfl*"
    ]
}


# ============================================================
# metric normalize
# ============================================================

def normalize_columns(df):

    cols = set(df.columns)


    # FedSLA
    if "current_test_macro_f1" in cols:

        return {
            "val_acc": "current_val_accuracy",
            "test_acc": "current_test_accuracy",
            "test_f1": "current_test_macro_f1",
            "best_test_f1": "best_test_macro_f1"
        }


    # FedSSP / FedStar official
    elif "curr_test_macro_f1" in cols:

        return {
            "val_acc": "curr_val_accuracy",
            "test_acc": "curr_test_accuracy",
            "test_f1": "curr_test_macro_f1",
            "best_test_f1": "best_test_macro_f1"
        }


    else:
        raise RuntimeError(
            "Unknown metrics format:\n"
            + str(df.columns.tolist())
        )



# ============================================================
# analyze single run
# ============================================================

def analyze_one(path):

    csv=os.path.join(path,"metrics.csv")

    if not os.path.exists(csv):
        return None


    df=pd.read_csv(csv)


    mapping=normalize_columns(df)


    # best validation round
    idx=df[mapping["val_acc"]].idxmax()


    row=df.loc[idx]


    return {

        "run":os.path.basename(path),

        "best_round":
            int(row.get(
                "best_round",
                row.get("current_round",
                        row.get("round",idx))
            )),

        "test_acc":
            float(row[mapping["test_acc"]]),


        "test_f1":
            float(row[mapping["test_f1"]]),


        "best_test_f1":
            float(row[mapping["best_test_f1"]]),


        "comm":
            float(
                row.get(
                    "current_total_comm_params",
                    row.get(
                        "total_comm_params",
                        0
                    )
                )
            )

    }



# ============================================================
# identify method
# ============================================================

def collect_method(method,patterns):

    results=[]


    for p in patterns:

        paths=glob.glob(
            os.path.join(
                RESULT_ROOT,
                p
            )
        )


        for path in paths:

            r=analyze_one(path)

            if r:
                r["method"]=method
                results.append(r)


    return results



# ============================================================
# main
# ============================================================


def main():

    all_results=[]


    for method,patterns in METHODS.items():

        print(
            "\nScanning",
            method
        )

        rs=collect_method(
            method,
            patterns
        )

        print(
            "found:",
            len(rs)
        )

        all_results.extend(rs)



    if len(all_results)==0:

        print(
            "No experiments found"
        )
        return



    df=pd.DataFrame(all_results)


    os.makedirs(
        "results/analysis_main",
        exist_ok=True
    )


    df.to_csv(
        "results/analysis_main/per_run.csv",
        index=False
    )



    print("\n")
    print("="*90)
    print("PER RUN RESULTS")
    print("="*90)

    print(
        df[
            [
                "method",
                "run",
                "best_round",
                "test_acc",
                "test_f1",
                "best_test_f1",
                "comm"
            ]
        ]
        .to_string(
            index=False
        )
    )



    # summary

    summary=[]


    for method,g in df.groupby("method"):

        summary.append({

            "method":
                method,


            "runs":
                len(g),


            "test_acc_mean":
                g.test_acc.mean(),


            "test_acc_std":
                g.test_acc.std(),


            "test_f1_mean":
                g.test_f1.mean(),


            "test_f1_std":
                g.test_f1.std(),


            "best_f1_mean":
                g.best_test_f1.mean(),


            "best_f1_std":
                g.best_test_f1.std(),


            "comm_mean":
                g.comm.mean()

        })


    sdf=pd.DataFrame(summary)



    sdf.to_csv(
        "results/analysis_main/summary.csv",
        index=False
    )


    print("\n")
    print("="*90)
    print("SUMMARY")
    print("="*90)


    print(
        sdf.to_string(
            index=False,
            float_format=lambda x:f"{x:.4f}"
        )
    )



    # ranking

    print("\n")
    print("="*90)
    print("RANK BY TEST F1")
    print("="*90)


    print(
        sdf.sort_values(
            "test_f1_mean",
            ascending=False
        )
        .to_string(
            index=False,
            float_format=lambda x:f"{x:.4f}"
        )
    )



if __name__=="__main__":

    main()