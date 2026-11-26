"""Turn a fusion result into a human-readable explanation."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .fusion import REASON_TEXT


def top_linear_terms(featurizer, lr_model, df_row, k: int = 8) -> Dict[str, List[Tuple[str, float]]]:
    """Local contribution of word/engineered features to the Logistic Regression score (coef * value).

    Character n-grams are skipped because they are not readable.
    """
    X = featurizer.transform(df_row).tocsr()
    coef = np.asarray(lr_model.clf.coef_).ravel()
    row = X[0]
    idx, vals = row.indices, row.data
    contrib = coef[idx] * vals
    names = featurizer.feature_names_[idx]
    pairs = [(str(n), float(c)) for n, c in zip(names, contrib) if not str(n).startswith("char::")]
    pretty = [(n.replace("word::", "").replace("eng::", "[feature] "), c) for n, c in pairs]
    pos = sorted([p for p in pretty if p[1] > 0], key=lambda t: -t[1])[:k]
    neg = sorted([p for p in pretty if p[1] < 0], key=lambda t: t[1])[:k]
    return {"spam": pos, "ham": neg}


def build_explanation(res: Dict) -> List[str]:
    lines: List[str] = []
    cfg = res["config"]
    d = res["decision"]
    codes = res["reason_codes"]
    why = "; ".join(REASON_TEXT[c] for c in codes)
    lines.append(f"Decision: {d} - {why}.")
    lines.append(
        f"Fused spam probability P = {res['p_spam']:.3f} (thresholds: HAM <= {cfg['tau_ham']:.2f}, "
        f"SPAM >= {cfg['tau_spam']:.2f}); confidence C = |2P-1| = {res['confidence']:.2f}."
    )
    n_spam = sum(1 for m in res["models"] if m["vote"] == "SPAM")
    n = len(res["models"])
    lines.append(
        f"Model votes: {n_spam} of {n} say SPAM, {n - n_spam} say HAM; disagreement D = {res['disagreement']:.2f} "
        f"(REVIEW if D > {cfg['delta_max']:.2f}), minority-vote fraction = {res['minority_fraction']:.2f} "
        f"(REVIEW if > {cfg['mu_max']:.2f})."
    )
    if "risk_guard" in codes:
        lines.append(f"Risk guard: heuristic risk score R = {res['risk_score']:.2f} >= {cfg['risk_guard']:.2f}.")
    ind = res["indicators"]
    if ind["triggered"]:
        lines.append("Risk indicators found: " + " | ".join(t for _, t in ind["triggered"]) + ".")
    else:
        lines.append("No explicit risk indicators (suspicious URLs, credential requests, urgency, header anomalies) were found.")
    if not ind["header_analysis_performed"]:
        lines.append("Sender/header analysis was NOT performed: no email headers were provided "
                     "(paste a full raw message or upload an .eml file to enable it).")
    terms = res.get("top_terms") or {}
    if terms.get("spam"):
        lines.append("Strongest spam-leaning terms (Logistic Regression): " +
                     ", ".join(f"{n} (+{c:.2f})" for n, c in terms["spam"][:5]) + ".")
    if terms.get("ham"):
        lines.append("Strongest ham-leaning terms (Logistic Regression): " +
                     ", ".join(f"{n} ({c:.2f})" for n, c in terms["ham"][:5]) + ".")
    return lines
