"""Métricas biométricas: FAR, FRR, accuracy e EER.

Convenção: label 1 = tentativa genuína, 0 = impostor.
O sistema aceita se score >= threshold.
"""
import numpy as np


def far_frr_curve(scores, labels):
    """Devolve (thresholds, far, frr) para todos os thresholds possíveis."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    gen = np.sort(scores[labels == 1])
    imp = np.sort(scores[labels == 0])
    thr = np.unique(scores)
    far = 1.0 - np.searchsorted(imp, thr, side="left") / len(imp)  # impostores aceites
    frr = np.searchsorted(gen, thr, side="left") / len(gen)        # genuínos rejeitados
    return thr, far, frr


def compute_eer(scores, labels):
    """Devolve (eer, threshold_no_eer)."""
    thr, far, frr = far_frr_curve(scores, labels)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(thr[i])


def metrics_at(scores, labels, threshold):
    """FAR, FRR e accuracy para um threshold fixo."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    accept = scores >= threshold
    return {
        "FAR": float(np.mean(accept[labels == 0])),
        "FRR": float(np.mean(~accept[labels == 1])),
        "accuracy": float(np.mean(accept == (labels == 1))),
        "threshold": float(threshold),
    }
