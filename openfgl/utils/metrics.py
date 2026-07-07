# import torch
# import torch.nn.functional as F
# import numpy as np
# from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
# from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
# from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
# from munkres import Munkres


# def compute_supervised_metrics(metrics, logits, labels, suffix):
#     """
#     Compute various supervised learning metrics based on provided logits and labels.

#     Args:
#         metrics (list of str): List of metric names to compute.
#         logits (torch.Tensor): Predicted logits from the model.
#         labels (torch.Tensor): Ground truth labels.
#         suffix (str): Suffix to append to the metric names in the result dictionary.

#     Raises:
#         ValueError: If AUC is requested for multi-class classification.

#     Returns:
#         dict: Dictionary containing the computed metrics.
#     """
#     result = {}
    
#     if logits.dtype == torch.long: # clustering labels
#         probs = logits.cpu().numpy()
#         preds = logits.cpu().numpy()
#         np_labels = labels.cpu().numpy()
#     else: # classification logits
#         if logits.dim() == 1: # binary
#             probs = F.sigmoid(logits)
#             preds = (probs > 0.5).long()
#         else:
#             probs = F.softmax(logits, dim=1) # multi
#             _, preds = torch.max(logits, 1)
            
#         probs = probs.cpu().numpy()
#         preds = preds.cpu().numpy()
#         np_labels = labels.cpu().numpy()
        
#     if "accuracy" in metrics:
#         result[f"accuracy_{suffix}"] = accuracy_score(np_labels, preds)
    
#     if "precision" in metrics:
#         result[f"precision_{suffix}"] = precision_score(np_labels, preds, average='weighted')

#     if "recall" in metrics:
#         result[f"recall_{suffix}"] = recall_score(np_labels, preds, average='weighted')
        
#     if "f1" in metrics:
#         result[f"f1_{suffix}"] = f1_score(np_labels, preds, average='weighted')
        
#     if "auc" in metrics:
#         if np_labels.max() > 1:
#             raise ValueError("AUC is not directly supported for multi-class classification.")
#         result[f"auc_{suffix}"] = roc_auc_score(np_labels, probs)

#     if "ap" in metrics:
#         result[f"ap_{suffix}"] = average_precision_score(np_labels, probs[:, 1].reshape(-1,1) if probs.ndim > 1 else probs)
        
#     # Clustering specific metrics
#     if "clustering_accuracy" in metrics:
#         result["clustering_accuracy"] = clustering_acc(np_labels, preds)
    
#     if "nmi" in metrics:
#         result["nmi"] = normalized_mutual_info_score(np_labels, preds)

#     if "ari" in metrics:
#         result["ari"] = adjusted_rand_score(np_labels, preds)
        
#     return result





# # similar to https://github.com/karenlatong/AGC-master/blob/master/metrics.py
# def clustering_acc(y_true, y_pred):
#     y_true = y_true - np.min(y_true)

#     l1 = list(set(y_true))
#     numclass1 = len(l1)

#     l2 = list(set(y_pred))
#     numclass2 = len(l2)

#     ind = 0
#     if numclass1 != numclass2:
#         for i in l1:
#             if i in l2:
#                 pass
#             else:
#                 y_pred[ind] = i
#                 ind += 1

#     l2 = list(set(y_pred))
#     numclass2 = len(l2)

#     if numclass1 != numclass2:
#         print("error")
#         return

#     cost = np.zeros((numclass1, numclass2), dtype=int)
#     for i, c1 in enumerate(l1):
#         mps = [i1 for i1, e1 in enumerate(y_true) if e1 == c1]
#         for j, c2 in enumerate(l2):
#             mps_d = [i1 for i1 in mps if y_pred[i1] == c2]
#             cost[i][j] = len(mps_d)

#     # match two clustering results by Munkres algorithm
#     m = Munkres()
#     cost = cost.__neg__().tolist()
#     indexes = m.compute(cost)

#     # get the match results
#     new_predict = np.zeros(len(y_pred))
#     for i, c in enumerate(l1):
#         # correponding label in l2:
#         c2 = l2[indexes[i][1]]

#         # ai is the index with label==c2 in the pred_label list
#         ai = [ind for ind, elm in enumerate(y_pred) if elm == c2]
#         new_predict[ai] = c

#     acc = accuracy_score(y_true, new_predict)

#     return acc

import torch
import torch.nn.functional as F
import numpy as np

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

from munkres import Munkres


def compute_supervised_metrics(metrics, logits, labels, suffix):
    """
    Compute supervised learning metrics.

    Supported classification metrics:
        accuracy
        precision
        recall
        f1
        macro_f1
        micro_f1
        weighted_f1
        auc
        ap

    Supported clustering metrics:
        clustering_accuracy
        nmi
        ari

    Args:
        metrics: list[str]
        logits: torch.Tensor
            - classification logits, or
            - clustering labels when dtype is torch.long
        labels: torch.Tensor
        suffix: str
            metric suffix, e.g. "train", "val", "test"

    Returns:
        dict
    """
    result = {}

    metrics = [m.lower() for m in metrics]

    np_labels = labels.detach().cpu().numpy()

    # ------------------------------------------------------------
    # Case 1: clustering predicted labels
    # ------------------------------------------------------------
    if logits.dtype == torch.long:
        preds = logits.detach().cpu().numpy()
        probs = preds

    # ------------------------------------------------------------
    # Case 2: classification logits
    # ------------------------------------------------------------
    else:
        if logits.dim() == 1:
            # binary classification, logits shape: [N]
            prob_pos = torch.sigmoid(logits)
            preds = (prob_pos > 0.5).long()

            probs = prob_pos.detach().cpu().numpy()
            preds = preds.detach().cpu().numpy()

        elif logits.dim() == 2 and logits.size(1) == 1:
            # binary classification, logits shape: [N, 1]
            prob_pos = torch.sigmoid(logits.view(-1))
            preds = (prob_pos > 0.5).long()

            probs = prob_pos.detach().cpu().numpy()
            preds = preds.detach().cpu().numpy()

        else:
            # multi-class classification, logits shape: [N, C]
            prob_all = F.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

            probs = prob_all.detach().cpu().numpy()
            preds = preds.detach().cpu().numpy()

    # ------------------------------------------------------------
    # Standard classification metrics
    # ------------------------------------------------------------
    if "accuracy" in metrics:
        result[f"accuracy_{suffix}"] = accuracy_score(np_labels, preds)

    if "precision" in metrics:
        result[f"precision_{suffix}"] = precision_score(
            np_labels,
            preds,
            average="weighted",
            zero_division=0,
        )

    if "recall" in metrics:
        result[f"recall_{suffix}"] = recall_score(
            np_labels,
            preds,
            average="weighted",
            zero_division=0,
        )

    # 原有 f1 继续保留为 weighted-F1，避免影响旧实验
    if "f1" in metrics:
        result[f"f1_{suffix}"] = f1_score(
            np_labels,
            preds,
            average="weighted",
            zero_division=0,
        )

    if "weighted_f1" in metrics:
        result[f"weighted_f1_{suffix}"] = f1_score(
            np_labels,
            preds,
            average="weighted",
            zero_division=0,
        )

    if "macro_f1" in metrics:
        result[f"macro_f1_{suffix}"] = f1_score(
            np_labels,
            preds,
            average="macro",
            zero_division=0,
        )

    if "micro_f1" in metrics:
        result[f"micro_f1_{suffix}"] = f1_score(
            np_labels,
            preds,
            average="micro",
            zero_division=0,
        )

    # ------------------------------------------------------------
    # AUC / AP
    # ------------------------------------------------------------
    if "auc" in metrics:
        unique_labels = np.unique(np_labels)

        if len(unique_labels) <= 1:
            # 当前客户端只有一个类别时，AUC 无法计算
            result[f"auc_{suffix}"] = 0.0

        elif np_labels.max() <= 1:
            # binary AUC
            if np.ndim(probs) == 2:
                if probs.shape[1] == 1:
                    auc_probs = probs.reshape(-1)
                else:
                    auc_probs = probs[:, 1]
            else:
                auc_probs = probs

            result[f"auc_{suffix}"] = roc_auc_score(np_labels, auc_probs)

        else:
            # multi-class AUC
            # 如果你不需要多分类 AUC，可以改成 raise ValueError
            result[f"auc_{suffix}"] = roc_auc_score(
                np_labels,
                probs,
                multi_class="ovr",
                average="macro",
            )

    if "ap" in metrics:
        unique_labels = np.unique(np_labels)

        if len(unique_labels) <= 1:
            result[f"ap_{suffix}"] = 0.0

        elif np_labels.max() <= 1:
            if np.ndim(probs) == 2:
                if probs.shape[1] == 1:
                    ap_probs = probs.reshape(-1)
                else:
                    ap_probs = probs[:, 1]
            else:
                ap_probs = probs

            result[f"ap_{suffix}"] = average_precision_score(np_labels, ap_probs)

        else:
            # 多分类 AP 不建议作为当前主指标，先返回 0 避免正式实验中断
            result[f"ap_{suffix}"] = 0.0

    # ------------------------------------------------------------
    # Clustering metrics
    # ------------------------------------------------------------
    if "clustering_accuracy" in metrics:
        result["clustering_accuracy"] = clustering_acc(np_labels, preds)

    if "nmi" in metrics:
        result["nmi"] = normalized_mutual_info_score(np_labels, preds)

    if "ari" in metrics:
        result["ari"] = adjusted_rand_score(np_labels, preds)

    return result


def clustering_acc(y_true, y_pred):
    """
    Clustering accuracy with Hungarian matching.

    Similar to:
    https://github.com/karenlatong/AGC-master/blob/master/metrics.py
    """
    y_true = y_true - np.min(y_true)
    y_pred = y_pred.copy()

    l1 = list(set(y_true))
    numclass1 = len(l1)

    l2 = list(set(y_pred))
    numclass2 = len(l2)

    ind = 0

    if numclass1 != numclass2:
        for i in l1:
            if i not in l2:
                if ind < len(y_pred):
                    y_pred[ind] = i
                    ind += 1

    l2 = list(set(y_pred))
    numclass2 = len(l2)

    if numclass1 != numclass2:
        print("error")
        return 0.0

    cost = np.zeros((numclass1, numclass2), dtype=int)

    for i, c1 in enumerate(l1):
        mps = [i1 for i1, e1 in enumerate(y_true) if e1 == c1]

        for j, c2 in enumerate(l2):
            mps_d = [i1 for i1 in mps if y_pred[i1] == c2]
            cost[i][j] = len(mps_d)

    m = Munkres()
    cost = cost.__neg__().tolist()
    indexes = m.compute(cost)

    new_predict = np.zeros(len(y_pred))

    for i, c in enumerate(l1):
        c2 = l2[indexes[i][1]]
        ai = [ind for ind, elm in enumerate(y_pred) if elm == c2]
        new_predict[ai] = c

    acc = accuracy_score(y_true, new_predict)

    return acc