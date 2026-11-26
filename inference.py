"""Persistence and single-email inference for AURORA-Mail (used by the Streamlit app and tests)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd
import sklearn

from .config import MODEL_DIR
from .explain import build_explanation, top_linear_terms
from .features import describe_indicators
from .fusion import DecisionFusion, FusionConfig
from .models import TrainedModel
from .parsing import RECORD_DEFAULTS, parse_email_bytes, record_from_text
from .training import Bundle


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def save_bundle(bundle: Bundle, metadata: Dict, model_dir: Path = MODEL_DIR) -> None:
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    for fam, fb in bundle.featurizers.items():
        joblib.dump(fb, model_dir / f"featurizer_{fam}.joblib", compress=3)
    for name, m in bundle.models.items():
        joblib.dump(m, model_dir / f"model_{slug(name)}.joblib", compress=3)
    joblib.dump(bundle.fusion, model_dir / "fusion.joblib")
    (model_dir / "fusion_config.json").write_text(json.dumps({
        "config": bundle.fusion.config.as_dict(),
        "weights": dict(zip(bundle.fusion.model_names, map(float, bundle.fusion.weights))),
        "calibration_logloss": bundle.fusion.calibration_logloss,
        "tuning": bundle.tuning,
    }, indent=2))
    meta = dict(metadata)
    meta.update(sklearn_version=sklearn.__version__, python=sys.version.split()[0],
                feature_set=bundle.feature_set, model_names=list(bundle.models),
                families=list(bundle.featurizers))
    (model_dir / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))


class AuroraPredictor:
    def __init__(self, featurizers, models: Dict[str, TrainedModel], fusion: DecisionFusion, metadata: Dict):
        self.featurizers, self.models, self.fusion, self.metadata = featurizers, models, fusion, metadata
        self.warnings = []
        trained_with = metadata.get("sklearn_version")
        if trained_with and trained_with != sklearn.__version__:
            self.warnings.append(
                f"Models were trained with scikit-learn {trained_with} but {sklearn.__version__} is installed; "
                "re-run train_aurora.py to avoid pickle incompatibilities.")

    @classmethod
    def available(cls, model_dir: Path = MODEL_DIR) -> bool:
        return (Path(model_dir) / "metadata.json").exists() and (Path(model_dir) / "fusion.joblib").exists()

    @classmethod
    def load(cls, model_dir: Path = MODEL_DIR) -> "AuroraPredictor":
        model_dir = Path(model_dir)
        if not cls.available(model_dir):
            raise FileNotFoundError(f"No AURORA-Mail models in {model_dir}. Run train_aurora.py first.")
        meta = json.loads((model_dir / "metadata.json").read_text())
        featurizers = {fam: joblib.load(model_dir / f"featurizer_{fam}.joblib") for fam in meta["families"]}
        from .inference import slug as _slug
        models = {n: joblib.load(model_dir / f"model_{_slug(n)}.joblib") for n in meta["model_names"]}
        fusion = joblib.load(model_dir / "fusion.joblib")
        return cls(featurizers, models, fusion, meta)

    # -- input helpers ---------------------------------------------------------------
    @staticmethod
    def record_from_raw(raw: bytes) -> Dict:
        return parse_email_bytes(raw)

    @staticmethod
    def record_from_fields(subject: str, body: str) -> Dict:
        return record_from_text(subject, body)

    # -- prediction ------------------------------------------------------------------
    def predict_record(self, rec: Dict, config: Optional[FusionConfig] = None, top_k: int = 8) -> Dict:
        full = dict(RECORD_DEFAULTS)
        full.update(rec)
        df = pd.DataFrame([full])
        ind = describe_indicators(full)
        probs, raws = [], []
        feats = {fam: fb.transform(df) for fam, fb in self.featurizers.items()}
        for name, m in self.models.items():
            s = m.raw_scores(feats[m.family])
            raws.append(float(s[0]))
            probs.append(float(m.calibrator.predict_proba(s)[0]))
        P = np.array([probs])
        cfg = config or self.fusion.config
        out = self.fusion.fuse(P, np.array([ind["risk_score"]]), cfg)
        rows = []
        for i, name in enumerate(self.models):
            rows.append({
                "name": name, "raw_score": raws[i], "p_spam": probs[i],
                "vote": "SPAM" if probs[i] >= 0.5 else "HAM",
                "weight": float(out.weights[i]), "log_odds_contribution": float(out.contributions[0, i]),
            })
        terms = {}
        if "Logistic Regression" in self.models:
            lr = self.models["Logistic Regression"]
            terms = top_linear_terms(self.featurizers[lr.family], lr, df, top_k)
        res = {
            "decision": str(out.decision[0]), "p_spam": float(out.p_fused[0]), "fused_log_odds": float(out.z[0]),
            "confidence": float(out.confidence[0]), "disagreement": float(out.disagreement[0]),
            "minority_fraction": float(out.minority_fraction[0]), "reason_codes": out.reasons[0],
            "models": rows, "indicators": ind, "risk_score": ind["risk_score"], "config": cfg.as_dict(),
            "top_terms": terms,
            "header_analysis_performed": ind["header_analysis_performed"],
            "warnings": list(self.warnings),
        }
        trained_on = self.metadata.get("datasets_used", [])
        if trained_on and set(trained_on) == {"SpamAssassin"}:
            res["warnings"].append(
                "These models were trained on the 2003 SpamAssassin corpus only; accuracy on modern or "
                "phishing-style email is untested. Add Enron-Spam / CSDMC2010 and retrain for cross-dataset learning.")
        res["explanation"] = build_explanation(res)
        return res
