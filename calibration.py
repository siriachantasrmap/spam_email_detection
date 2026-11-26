"""Platt-style probability calibration on a held-out calibration split.

Every classifier -- including Linear SVM, SGD, Naive Bayes and the tree ensembles whose native
scores are not comparable probabilities -- is mapped through its own sigmoid
    p = sigmoid(a * s + b)
fitted on the calibration split only, where s is the model's raw score (a log-odds-like value).
This puts all six models on a common probability scale before fusion.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

EPS = 1e-3


def raw_score(clf, X) -> np.ndarray:
    """Model-agnostic raw spam score (higher = more spam), approximately a log-odds."""
    if hasattr(clf, "decision_function"):
        return np.asarray(clf.decision_function(X), dtype=float).ravel()
    if hasattr(clf, "predict_log_proba"):  # MultinomialNB -> log P(spam) - log P(ham)
        lp = clf.predict_log_proba(X)
        classes = list(clf.classes_)
        return np.asarray(lp[:, classes.index(1)] - lp[:, classes.index(0)], dtype=float)
    proba = np.clip(clf.predict_proba(X)[:, list(clf.classes_).index(1)], EPS, 1 - EPS)
    return np.log(proba / (1 - proba))


def raw_score_clipped(clf, X, clip: float = 30.0) -> np.ndarray:
    if hasattr(clf, "estimators_"):  # forests: vote fractions are 0/1 at the extremes -> clip before logit
        proba = np.clip(clf.predict_proba(X)[:, list(clf.classes_).index(1)], EPS, 1 - EPS)
        return np.log(proba / (1 - proba))
    return np.clip(raw_score(clf, X), -clip, clip)


class PlattCalibrator:
    def __init__(self):
        self.a_, self.b_ = 1.0, 0.0
        self.fitted_ = False

    def fit(self, scores: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        scores = np.asarray(scores, dtype=float).reshape(-1, 1)
        y = np.asarray(y, dtype=int)
        if len(np.unique(y)) < 2:
            raise ValueError("Calibration split must contain both classes.")
        # Very weak L2 (C large) keeps the fit stable if the scores are perfectly separable.
        lr = LogisticRegression(C=1e3, solver="lbfgs", max_iter=1000)
        lr.fit(scores, y)
        self.a_, self.b_ = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        self.fitted_ = True
        return self

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        return expit(self.a_ * np.asarray(scores, dtype=float) + self.b_)
