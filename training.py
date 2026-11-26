"""Training protocol: leakage-safe splitting, feature fitting, six classifiers, calibration, fusion."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .calibration import PlattCalibrator
from .features import FeatureBuilder, risk_scores
from .fusion import DecisionFusion, FusionConfig
from .models import MODEL_ORDER, MODEL_SPECS, TrainedModel, fit_model


def make_splits(df: pd.DataFrame, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """60/20/20 train/calibration/test split.

    * grouped by near-duplicate template ``group_id`` so campaigns never straddle splits,
    * stratified by dataset+label so every source/class appears in every split.
    Returns positional index arrays (train, cal, test).
    """
    strata = (df["dataset"].astype(str) + "|" + df["label"].astype(str)).to_numpy()
    groups = df["group_id"].to_numpy()
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = [te for _, te in skf.split(np.zeros(len(df)), strata, groups)]
    test, cal = folds[0], folds[1]
    train = np.concatenate(folds[2:])
    # leakage guards
    g = lambda idx: set(groups[idx])
    assert not (g(train) & g(cal)) and not (g(train) & g(test)) and not (g(cal) & g(test)), "group leakage"
    keys = df["norm_key"].to_numpy()
    assert not (set(keys[train]) & set(keys[test])) and not (set(keys[train]) & set(keys[cal])), "duplicate leakage"
    return np.sort(train), np.sort(cal), np.sort(test)


def label_array(df: pd.DataFrame) -> np.ndarray:
    return (df["label"].to_numpy() == "spam").astype(int)


@dataclass
class Bundle:
    feature_set: str
    featurizers: Dict[str, FeatureBuilder]
    models: Dict[str, TrainedModel]
    fusion: DecisionFusion
    timings: Dict[str, float] = field(default_factory=dict)
    tuning: Dict[str, object] = field(default_factory=dict)
    seed: int = 42

    @property
    def model_names(self) -> List[str]:
        return list(self.models)

    def score(self, df: pd.DataFrame) -> Dict[str, object]:
        """Raw scores and calibrated probabilities for every model, with timing."""
        feats, ftime = {}, {}
        for fam, fb in self.featurizers.items():
            t0 = time.perf_counter()
            feats[fam] = fb.transform(df)
            ftime[fam] = time.perf_counter() - t0
        raw, prob, ptime = [], [], {}
        for name, m in self.models.items():
            X = feats[m.family]
            t0 = time.perf_counter()
            s = m.raw_scores(X)
            ptime[name] = time.perf_counter() - t0
            raw.append(s)
            prob.append(m.calibrator.predict_proba(s))
        return {"raw": np.column_stack(raw), "prob": np.column_stack(prob),
                "predict_time_s": ptime, "feature_time_s": ftime, "names": self.model_names}


def train_all(train_df: pd.DataFrame, cal_df: pd.DataFrame, feature_set: str = "full", seed: int = 42,
              n_jobs: int = -1, model_names: Sequence[str] = MODEL_ORDER, tune_fusion: bool = False,
              fusion_config: Optional[FusionConfig] = None, risk_cal: Optional[np.ndarray] = None,
              verbose: bool = True) -> Bundle:
    """Fit featurizers + classifiers on ``train_df``; calibrators, weights and thresholds on ``cal_df`` only."""
    log = print if verbose else (lambda *a, **k: None)
    y_train, y_cal = label_array(train_df), label_array(cal_df)
    families = sorted({MODEL_SPECS[n][0] for n in model_names})
    featurizers, Xtr, Xcal, timings = {}, {}, {}, {}
    for fam in families:
        t0 = time.perf_counter()
        fb = FeatureBuilder(feature_set, fam)
        Xtr[fam] = fb.fit_transform(train_df)
        timings[f"feature_fit_{fam}_s"] = time.perf_counter() - t0
        Xcal[fam] = fb.transform(cal_df)
        featurizers[fam] = fb
        log(f"  [{feature_set}/{fam}] features: {Xtr[fam].shape[1]} dims, fit+transform {timings[f'feature_fit_{fam}_s']:.1f}s")

    models: Dict[str, TrainedModel] = {}
    for name in model_names:
        fam, imb = MODEL_SPECS[name]
        clf, t_fit = fit_model(name, Xtr[fam], y_train, seed, n_jobs)
        tm = TrainedModel(name, fam, clf, PlattCalibrator(), t_fit, imb)
        s_cal = tm.raw_scores(Xcal[fam])
        tm.calibrator.fit(s_cal, y_cal)
        models[name] = tm
        log(f"  trained {name:<24s} fit {t_fit:6.2f}s  calib a={tm.calibrator.a_:.3f} b={tm.calibrator.b_:.3f}")

    fusion = DecisionFusion(list(models), fusion_config or FusionConfig.from_costs())
    P_cal = np.column_stack([m.calibrator.predict_proba(m.raw_scores(Xcal[m.family])) for m in models.values()])
    fusion.fit_weights(P_cal, y_cal)
    tuning = {}
    if tune_fusion:
        tuning = fusion.tune(P_cal, y_cal, risk_cal)
        log(f"  fusion tuned on calibration split: {tuning['config']}")
    return Bundle(feature_set, featurizers, models, fusion, timings, tuning, seed)
