"""Metrics, bootstrap confidence intervals and plots."""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, log_loss, matthews_corrcoef, precision_score, recall_score, roc_auc_score)


def binary_metrics(y: np.ndarray, pred: np.ndarray, score: Optional[np.ndarray] = None,
                   prob: Optional[np.ndarray] = None) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {
        "accuracy": accuracy_score(y, pred),
        "precision_spam": precision_score(y, pred, zero_division=0),
        "recall_spam": recall_score(y, pred, zero_division=0),
        "f1_spam": f1_score(y, pred, zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
        "false_positives": int(fp), "false_negatives": int(fn), "true_positives": int(tp), "true_negatives": int(tn),
        "fpr": fp / max(fp + tn, 1), "fnr": fn / max(fn + tp, 1),
    }
    if score is not None and len(np.unique(y)) == 2:
        out["roc_auc"] = roc_auc_score(y, score)
        out["pr_auc"] = average_precision_score(y, score)
    if prob is not None:
        p = np.clip(prob, 1e-6, 1 - 1e-6)
        out["log_loss"] = log_loss(y, p, labels=[0, 1])
        out["brier"] = brier_score_loss(y, p)
        out["ece"] = expected_calibration_error(y, p)
    return out


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def bootstrap_ci(y: np.ndarray, pred: np.ndarray, fn=accuracy_score, n: int = 1000, seed: int = 0,
                 alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    N = len(y)
    vals = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, N, N)
        vals[i] = fn(y[idx], pred[idx])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def fusion_summary(y: np.ndarray, decision: np.ndarray, p_fused: np.ndarray) -> Dict[str, float]:
    dec = np.asarray(decision)
    decided = dec != "REVIEW"
    n = len(y)
    pred_decided = (dec[decided] == "SPAM").astype(int)
    out = {
        "n": n, "coverage": float(decided.mean()), "review_rate": float((~decided).mean()),
        "n_review": int((~decided).sum()),
        "auto_HAM": int((dec == "HAM").sum()), "auto_SPAM": int((dec == "SPAM").sum()),
        "false_positives_auto": int(((dec == "SPAM") & (y == 0)).sum()),
        "false_negatives_auto": int(((dec == "HAM") & (y == 1)).sum()),
        "accuracy_on_decided": float(accuracy_score(y[decided], pred_decided)) if decided.any() else float("nan"),
        "accuracy_review_as_error": float((((dec == "SPAM") & (y == 1)) | ((dec == "HAM") & (y == 0))).mean()),
        "spam_in_review": int(((dec == "REVIEW") & (y == 1)).sum()),
        "ham_in_review": int(((dec == "REVIEW") & (y == 0)).sum()),
        "forced_accuracy_P_ge_0.5": float(accuracy_score(y, (p_fused >= 0.5).astype(int))),
    }
    return out


def comparison_plot(df: pd.DataFrame, path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(df))
    err = np.vstack([df["accuracy"] - df["acc_ci_low"], df["acc_ci_high"] - df["accuracy"]]) * 100
    ax.bar(x, df["accuracy"] * 100, yerr=err, capsize=4, color="#4C78A8")
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"], rotation=20, ha="right")
    lo = max(0, float((df["acc_ci_low"] * 100).min()) - 3)
    ax.set_ylim(lo, 100)
    ax.set_ylabel("Test accuracy (%) with 95% bootstrap CI")
    ax.set_title(title)
    for i, v in enumerate(df["accuracy"] * 100):
        ax.text(i, lo + 0.15, f"{v:.2f}", ha="center", va="bottom", fontsize=9, color="white", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def confusion_grid(y: np.ndarray, preds: Dict[str, np.ndarray], path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(preds)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (name, pred) in zip(axes, preds.items()):
        cm = confusion_matrix(y, pred, labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["HAM", "SPAM"]); ax.set_yticklabels(["HAM", "SPAM"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(name, fontsize=10)
    for ax in axes[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fusion_outcome_plot(y: np.ndarray, decision: np.ndarray, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["HAM", "SPAM", "REVIEW"]
    ham = [int(((decision == l) & (y == 0)).sum()) for l in labels]
    spam = [int(((decision == l) & (y == 1)).sum()) for l in labels]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.bar(labels, ham, label="true HAM", color="#59A14F")
    ax.bar(labels, spam, bottom=ham, label="true SPAM", color="#E15759")
    ax.set_ylabel("Test emails"); ax.set_title("AURORA-Mail decision vs ground truth (test split)")
    ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def reliability_plot(y: np.ndarray, probs: Dict[str, np.ndarray], path, bins: int = 10):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    edges = np.linspace(0, 1, bins + 1)
    for name, p in probs.items():
        idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
        xs, ys = [], []
        for b in range(bins):
            m = idx == b
            if m.sum() >= 5:
                xs.append(p[m].mean()); ys.append(y[m].mean())
        ax.plot(xs, ys, marker="o", ms=3, label=name)
    ax.set_xlabel("Predicted spam probability"); ax.set_ylabel("Observed spam fraction")
    ax.set_title("Reliability of calibrated probabilities (test split)"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
