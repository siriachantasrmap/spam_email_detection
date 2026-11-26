"""The six classifiers and their training protocol."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from .calibration import PlattCalibrator, raw_score_clipped

# name -> (feature family, short description of imbalance handling)
MODEL_SPECS: Dict[str, Tuple[str, str]] = {
    "Multinomial Naive Bayes": ("linear", "fit_prior=False (uniform class prior)"),
    "Logistic Regression": ("linear", "class_weight='balanced'"),
    "Linear SVM": ("linear", "class_weight='balanced'"),
    "Random Forest": ("tree", "class_weight='balanced_subsample'"),
    "Extra Trees": ("tree", "class_weight='balanced'"),
    "SGD Classifier": ("linear", "class_weight='balanced'"),
}
MODEL_ORDER = list(MODEL_SPECS)


def build_classifier(name: str, seed: int = 42, n_jobs: int = -1):
    """Fixed, documented hyper-parameters. They are NOT tuned per model (identical protocol for all)."""
    if name == "Multinomial Naive Bayes":
        return MultinomialNB(alpha=0.1, fit_prior=False)
    if name == "Logistic Regression":
        return LogisticRegression(C=10.0, class_weight="balanced", max_iter=3000, solver="liblinear", random_state=seed)
    if name == "Linear SVM":
        return LinearSVC(C=1.0, class_weight="balanced", max_iter=10000, random_state=seed)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=n_jobs,
                                      random_state=seed)
    if name == "Extra Trees":
        return ExtraTreesClassifier(n_estimators=300, class_weight="balanced", n_jobs=n_jobs, random_state=seed)
    if name == "SGD Classifier":
        return SGDClassifier(loss="modified_huber", alpha=1e-4, class_weight="balanced", max_iter=2000,
                             tol=1e-4, random_state=seed)
    raise KeyError(name)


@dataclass
class TrainedModel:
    name: str
    family: str
    clf: object
    calibrator: PlattCalibrator
    train_time_s: float
    imbalance_handling: str

    def raw_scores(self, X) -> np.ndarray:
        return raw_score_clipped(self.clf, X)

    def calibrated(self, X) -> np.ndarray:
        return self.calibrator.predict_proba(self.raw_scores(X))


def fit_model(name: str, X_train, y_train, seed: int = 42, n_jobs: int = -1) -> Tuple[object, float]:
    clf = build_classifier(name, seed, n_jobs)
    t0 = time.perf_counter()
    clf.fit(X_train, y_train)
    return clf, time.perf_counter() - t0
