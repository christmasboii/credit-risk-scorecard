"""Discrimination metrics used in credit risk: AUC, Gini, KS."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def auc(y, p) -> float:
    return float(roc_auc_score(y, p))


def gini(y, p) -> float:
    return 2 * auc(y, p) - 1


def ks(y, p) -> float:
    """Max distance between the cumulative bad and good score distributions."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def summary(y, p) -> dict:
    return {"auc": auc(y, p), "gini": gini(y, p), "ks": ks(y, p)}
