"""Decision fusion with uncertainty-aware HAM / SPAM / REVIEW outcomes.

Mathematical definition (also in docs/AURORA_Mail_Methodology.md)
-----------------------------------------------------------------
For M models (M = 6) and one email:

  s_m   raw score of model m (log-odds-like; higher = more spam)
  p_m   = sigmoid(a_m * s_m + b_m)             calibrated P(spam); (a_m, b_m) fitted on the calibration split
  l_m   = logit(clip(p_m, eps, 1 - eps))
  w_m   = softmax_m(-lambda * L_m)              reliability weight; L_m = calibration-split log loss of model m
                                                (lambda = 0 gives equal weights)
  z     = sum_m w_m * l_m                       fused log-odds (log-linear opinion pool)
  P     = sigmoid(z)                            fused spam probability
  pbar  = sum_m w_m * p_m
  D     = min(1, 2 * sqrt(sum_m w_m * (p_m - pbar)^2))   weighted disagreement, in [0, 1]
  mu    = min(n_spam, n_ham) / M                minority-vote fraction, n_spam = #{m : p_m >= 0.5}
  C     = |2P - 1|                              confidence, in [0, 1]
  R     in [0, 1]                               heuristic risk score from explicit indicators (optional)

Decision rule (thresholds are configurable):

  REVIEW  if D > delta_max                      (models disagree)
  REVIEW  if mu > mu_max                        (too many dissenting votes)
  SPAM    if P >= tau_spam
  HAM     if P <= tau_ham   (and, if risk guard enabled, R < rho; otherwise REVIEW)
  REVIEW  otherwise                             (low confidence / ambiguous band)

The first matching rule wins; the reason codes of every rule that fired are returned for explanation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.special import expit, logit

EPS = 1e-4
HAM, SPAM, REVIEW = "HAM", "SPAM", "REVIEW"


@dataclass
class FusionConfig:
    tau_spam: float = 0.90      # P >= tau_spam -> SPAM
    tau_ham: float = 0.10       # P <= tau_ham  -> HAM
    delta_max: float = 0.50     # D > delta_max -> REVIEW (disagreement)
    mu_max: float = 1 / 3       # minority-vote fraction above this -> REVIEW
    risk_guard: Optional[float] = None  # rho; if set, a HAM decision with R >= rho becomes REVIEW
    weighting_lambda: float = 2.0       # 0 => equal weights

    @classmethod
    def from_costs(cls, cost_fp: float = 5.0, cost_fn: float = 2.0, cost_review: float = 0.25, **kw) -> "FusionConfig":
        """Chow reject-option thresholds for calibrated P: SPAM if (1-P)*cost_fp <= cost_review,
        HAM if P*cost_fn <= cost_review  =>  tau_spam = 1 - cr/cfp,  tau_ham = cr/cfn."""
        return cls(tau_spam=1 - cost_review / cost_fp, tau_ham=cost_review / cost_fn, **kw)

    def validate(self):
        if not 0.0 <= self.tau_ham < self.tau_spam <= 1.0:
            raise ValueError("Require 0 <= tau_ham < tau_spam <= 1.")
        if not 0.0 <= self.delta_max <= 1.0:
            raise ValueError("delta_max must be in [0, 1].")
        if not 0.0 <= self.mu_max <= 0.5:
            raise ValueError("mu_max must be in [0, 0.5].")

    def set_symmetric_confidence(self, c_min: float) -> "FusionConfig":
        """Convenience: require confidence C = |2P-1| >= c_min on both sides (tau_spam=(1+c)/2, tau_ham=(1-c)/2)."""
        self.tau_spam, self.tau_ham = (1 + c_min) / 2, (1 - c_min) / 2
        return self

    def as_dict(self):
        return asdict(self)


REASON_TEXT = {
    "disagreement": "the models disagree strongly with each other",
    "minority_votes": "too many individual models voted for the opposite class",
    "low_confidence": "the fused spam probability is inside the uncertain band between the HAM and SPAM thresholds",
    "risk_guard": "the model score says HAM, but explicit risk indicators in the message are strong",
    "confident_spam": "the fused spam probability is above the SPAM threshold and the models agree",
    "confident_ham": "the fused spam probability is below the HAM threshold and the models agree",
}


@dataclass
class FusionOutput:
    p_fused: np.ndarray
    z: np.ndarray
    disagreement: np.ndarray
    minority_fraction: np.ndarray
    confidence: np.ndarray
    decision: np.ndarray            # array of "HAM"/"SPAM"/"REVIEW"
    reasons: List[List[str]]        # reason codes per row
    weights: np.ndarray
    contributions: np.ndarray       # (n, M) w_m * l_m


class DecisionFusion:
    def __init__(self, model_names: Sequence[str], config: Optional[FusionConfig] = None):
        self.model_names = list(model_names)
        self.config = config or FusionConfig()
        self.weights = np.full(len(self.model_names), 1.0 / len(self.model_names))
        self.calibration_logloss: Dict[str, float] = {}

    # --- fitting -----------------------------------------------------------------------
    def fit_weights(self, P_cal: np.ndarray, y_cal: np.ndarray, select_lambda: bool = True) -> "DecisionFusion":
        """Reliability weights from calibration-split log loss (no labels from the test split).

        If ``select_lambda`` the sharpness lambda is chosen from {0, 2, 10, 30, 100} to minimise the fused
        log loss on the calibration split (one scalar, five candidates)."""
        P = np.clip(P_cal, EPS, 1 - EPS)
        y = np.asarray(y_cal, dtype=float)[:, None]
        ll = -(y * np.log(P) + (1 - y) * np.log(1 - P)).mean(axis=0)
        self.calibration_logloss = dict(zip(self.model_names, map(float, ll)))
        def weights_for(lam):
            lg = -lam * ll
            lg = lg - lg.max()
            w = np.exp(lg)
            return w / w.sum()

        if select_lambda:
            L = logit(P)
            best = None
            for lam in (0.0, 2.0, 10.0, 30.0, 100.0):
                pf = np.clip(expit((weights_for(lam)[None, :] * L).sum(axis=1)), EPS, 1 - EPS)
                loss = -(y[:, 0] * np.log(pf) + (1 - y[:, 0]) * np.log(1 - pf)).mean()
                if best is None or loss < best[0] - 1e-9:
                    best = (loss, lam)
            self.config.weighting_lambda = best[1]
        self.weights = weights_for(self.config.weighting_lambda)
        return self

    # --- inference ---------------------------------------------------------------------
    def fuse(self, P: np.ndarray, risk: Optional[np.ndarray] = None,
             config: Optional[FusionConfig] = None, with_reasons: bool = True) -> FusionOutput:
        cfg = config or self.config
        cfg.validate()
        P = np.atleast_2d(np.asarray(P, dtype=float))
        n, M = P.shape
        w = self.weights
        Pc = np.clip(P, EPS, 1 - EPS)
        contrib = w[None, :] * logit(Pc)
        z = contrib.sum(axis=1)
        p_fused = expit(z)
        pbar = (P * w[None, :]).sum(axis=1)
        var = (w[None, :] * (P - pbar[:, None]) ** 2).sum(axis=1)
        D = np.minimum(1.0, 2.0 * np.sqrt(var))
        votes_spam = (P >= 0.5).sum(axis=1)
        mu = np.minimum(votes_spam, M - votes_spam) / M
        conf = np.abs(2 * p_fused - 1)
        risk_arr = np.zeros(n) if risk is None else np.asarray(risk, dtype=float)

        dis = D > cfg.delta_max
        minr = mu > cfg.mu_max
        agree = ~dis & ~minr
        spam_m = agree & (p_fused >= cfg.tau_spam)
        ham_cand = agree & ~spam_m & (p_fused <= cfg.tau_ham)
        guard = ham_cand & (risk_arr >= cfg.risk_guard) if cfg.risk_guard is not None else np.zeros(n, dtype=bool)
        ham_m = ham_cand & ~guard
        decisions = np.full(n, REVIEW, dtype=object)
        decisions[spam_m] = SPAM
        decisions[ham_m] = HAM
        reasons: List[List[str]] = []
        if with_reasons:
            for i in range(n):
                if dis[i] or minr[i]:
                    r = (["disagreement"] if dis[i] else []) + (["minority_votes"] if minr[i] else [])
                elif spam_m[i]:
                    r = ["confident_spam"]
                elif ham_m[i]:
                    r = ["confident_ham"]
                elif guard[i]:
                    r = ["risk_guard"]
                else:
                    r = ["low_confidence"]
                reasons.append(r)
        return FusionOutput(p_fused, z, D, mu, conf, decisions, reasons, w.copy(), contrib)

    # --- threshold tuning ------------------------------------------------------------------
    def tune(self, P_cal: np.ndarray, y_cal: np.ndarray, risk_cal: Optional[np.ndarray] = None,
             cost_fp: float = 5.0, cost_fn: float = 1.0, cost_review: float = 0.3) -> Dict[str, object]:
        """Choose (tau_ham, tau_spam, delta_max, mu_max, rho) minimising expected cost on the calibration split.

        cost = cost_fp * #HAM-sent-to-SPAM + cost_fn * #SPAM-sent-to-HAM + cost_review * #REVIEW
        (a reject-option / Chow-style objective). Defaults say: blocking a legitimate email is five
        times worse than letting one spam through, and a human review costs 0.3 of a miss.
        """
        y = np.asarray(y_cal, dtype=int)
        base = self.config
        best = None
        grid_ham = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
        grid_spam = [0.60, 0.70, 0.80, 0.90, 0.95, 0.98]
        grid_delta = [0.30, 0.40, 0.50, 0.60, 0.80, 1.00]
        grid_mu = [1 / 6, 2 / 6, 3 / 6]
        grid_rho = [None, 0.5, 0.6, 0.7, 0.8] if risk_cal is not None else [None]
        for th in grid_ham:
            for ts in grid_spam:
                if th >= ts:
                    continue
                for dl in grid_delta:
                    for mu in grid_mu:
                        for rho in grid_rho:
                            cfg = FusionConfig(ts, th, dl, mu, rho, base.weighting_lambda)
                            out = self.fuse(P_cal, risk_cal, cfg, with_reasons=False)
                            dec = out.decision
                            fp = int(((dec == SPAM) & (y == 0)).sum())
                            fn = int(((dec == HAM) & (y == 1)).sum())
                            rv = int((dec == REVIEW).sum())
                            cost = cost_fp * fp + cost_fn * fn + cost_review * rv
                            # tie-break: prefer fewer reviews, then less aggressive guard
                            key = (cost, rv, 0 if rho is None else 1)
                            if best is None or key < best[0]:
                                best = (key, cfg, dict(fp=fp, fn=fn, review=rv, cost=cost))
        self.config = best[1]
        return {"config": best[1].as_dict(), "calibration_split": best[2],
                "costs": dict(cost_fp=cost_fp, cost_fn=cost_fn, cost_review=cost_review)}
