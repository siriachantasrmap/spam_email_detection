"""Train, calibrate, fuse and evaluate AURORA-Mail.

Usage:  python train_aurora.py [--feature-set full] [--skip-ablation] [--rebuild]

Protocol
  1. Read data/aurora/unified_emails.csv (built by prepare_multidataset.py; built automatically if missing).
  2. 60/20/20 train / calibration / test split, grouped by near-duplicate template and stratified by
     dataset+label (no group or duplicate text is shared between splits).
  3. Fit TF-IDF + engineered features and six classifiers on TRAIN only.
  4. Fit Platt calibrators, fusion weights and fusion thresholds on CALIBRATION only.
  5. Report everything on TEST (never used for fitting or tuning).
"""
import argparse
import json
import platform
import time
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from aurora.config import DATA_DIR, MODEL_DIR, RESULTS_DIR, SEED, UNIFIED_CSV
from aurora.datasets import build_unified_dataset, read_unified, save_unified
from aurora.evaluation import (binary_metrics, bootstrap_ci, comparison_plot, confusion_grid, fusion_outcome_plot,
                               fusion_summary, reliability_plot)
from aurora.features import FEATURE_SETS, add_engineered_columns, risk_scores
from aurora.fusion import DecisionFusion, FusionConfig
from aurora.inference import save_bundle
from aurora.models import MODEL_ORDER, MODEL_SPECS
from aurora.training import label_array, make_splits, train_all

warnings.filterwarnings("ignore", category=FutureWarning)

COSTS = dict(cost_fp=5.0, cost_fn=2.0, cost_review=0.25)


def fusion_cost(y, decision):
    dec = np.asarray(decision)
    fp = int(((dec == "SPAM") & (y == 0)).sum())
    fn = int(((dec == "HAM") & (y == 1)).sum())
    rv = int((dec == "REVIEW").sum())
    return (COSTS["cost_fp"] * fp + COSTS["cost_fn"] * fn + COSTS["cost_review"] * rv) / len(y)


def per_model_table(bundle, scored, y, n_boot):
    rows = []
    n_test = len(y)
    for i, name in enumerate(bundle.model_names):
        raw, prob = scored["raw"][:, i], scored["prob"][:, i]
        pred = (raw > 0).astype(int)
        m = binary_metrics(y, pred, raw, prob)
        lo, hi = bootstrap_ci(y, pred, accuracy_score, n_boot)
        flo, fhi = bootstrap_ci(y, pred, lambda a, b: f1_score(a, b, zero_division=0), n_boot)
        tm = bundle.models[name]
        rows.append({
            "model": name, "feature_family": tm.family, "imbalance_handling": tm.imbalance_handling, **m,
            "acc_ci_low": lo, "acc_ci_high": hi, "f1_ci_low": flo, "f1_ci_high": fhi,
            "train_time_s": tm.train_time_s,
            "predict_time_s_test": scored["predict_time_s"][name],
            "predict_ms_per_email": 1000 * scored["predict_time_s"][name] / n_test,
        })
    return pd.DataFrame(rows)


def evaluate_baseline(train_df, test_df):
    """Original project configuration (TF-IDF 20k, english stop words; NB / LR) re-run on the AURORA split."""
    txt = lambda d: (d["subject"] + "\n" + d["body"]).str.strip()
    ytr, yte = train_df["label"], test_df["label"]
    out = []
    for name, clf in (("Baseline TF-IDF + Multinomial NB", MultinomialNB()),
                      ("Baseline TF-IDF + Logistic Regression", LogisticRegression(max_iter=1000, random_state=42))):
        pipe = Pipeline([("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", max_features=20000)),
                         ("classifier", clf)])
        pipe.fit(txt(train_df), ytr)
        pred = pipe.predict(txt(test_df))
        y = (yte == "spam").astype(int).to_numpy()
        p = (pred == "spam").astype(int)
        m = binary_metrics(y, p)
        lo, hi = bootstrap_ci(y, p, accuracy_score, 1000)
        out.append({"model": name, **m, "acc_ci_low": lo, "acc_ci_high": hi})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-set", default="full", choices=list(FEATURE_SETS))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--rebuild", action="store_true", help="rebuild unified dataset from raw corpora first")
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--tune-fusion", action="store_true", help="empirically tune thresholds on the calibration split (can overfit small sets)")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--csdmc-spam-label", default="auto")
    args = ap.parse_args()
    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.rebuild or not UNIFIED_CSV.exists():
        print("Building unified dataset ...")
        lab = args.csdmc_spam_label if args.csdmc_spam_label == "auto" else int(args.csdmc_spam_label)
        df0, _, _ = build_unified_dataset(DATA_DIR, lab)
        save_unified(df0)
    df = read_unified()
    print(f"Loaded {len(df)} emails from {df['dataset'].nunique()} dataset(s): {sorted(df['dataset'].unique())}")

    print("Computing engineered features + heuristic risk scores ...")
    df = add_engineered_columns(df)
    df["risk"] = risk_scores(df)

    tr_i, ca_i, te_i = make_splits(df, args.seed)
    train_df, cal_df, test_df = df.iloc[tr_i].reset_index(drop=True), df.iloc[ca_i].reset_index(drop=True), df.iloc[te_i].reset_index(drop=True)
    y_test = label_array(test_df)
    split_counts = pd.DataFrame({
        "train": train_df.groupby(["dataset", "label"]).size(), "calibration": cal_df.groupby(["dataset", "label"]).size(),
        "test": test_df.groupby(["dataset", "label"]).size()}).fillna(0).astype(int)
    print("\nSplit sizes (grouped + stratified; no group/duplicate shared across splits)\n", split_counts.to_string())

    print(f"\nTraining AURORA-Mail (feature set = {args.feature_set}) ...")
    bundle = train_all(train_df, cal_df, args.feature_set, args.seed, args.n_jobs, risk_cal=cal_df["risk"].to_numpy(), tune_fusion=args.tune_fusion)
    scored = bundle.score(test_df)

    # ---- per-model comparison ------------------------------------------------------------------
    comp = per_model_table(bundle, scored, y_test, args.bootstrap)
    best_name = comp.sort_values(["accuracy", "f1_spam"], ascending=False).iloc[0]["model"]
    comp["selected_best_by_test_accuracy"] = comp["model"] == best_name
    print("\n==== Model comparison on TEST (identical split / protocol) ====")
    cols = ["model", "accuracy", "acc_ci_low", "acc_ci_high", "precision_spam", "recall_spam", "f1_spam", "roc_auc",
            "false_positives", "false_negatives", "train_time_s", "predict_ms_per_email"]
    print(comp[cols].round(4).to_string(index=False))
    comp.to_csv(RESULTS_DIR / "aurora_model_comparison.csv", index=False)

    # ---- fusion on test --------------------------------------------------------------------
    P_test, risk_test = scored["prob"], test_df["risk"].to_numpy()
    cfg = bundle.fusion.config
    variants = {}
    variants["AURORA fusion (tuned config)"] = bundle.fusion.fuse(P_test, risk_test, cfg)
    variants["AURORA fusion, risk guard off"] = bundle.fusion.fuse(P_test, risk_test, FusionConfig(**{**cfg.as_dict(), "risk_guard": None}))
    eq = DecisionFusion(bundle.model_names, FusionConfig(**cfg.as_dict()))  # equal weights (default init)
    variants["AURORA fusion, disagreement rules off"] = bundle.fusion.fuse(P_test, risk_test, FusionConfig(**{**cfg.as_dict(), "delta_max": 1.0, "mu_max": 0.5}))
    for rho in (0.5, 0.6, 0.7, 0.8):
        variants[f"AURORA fusion, risk guard rho={rho}"] = bundle.fusion.fuse(P_test, risk_test, FusionConfig(**{**cfg.as_dict(), "risk_guard": rho}))
    variants["AURORA fusion, equal weights"] = eq.fuse(P_test, risk_test, cfg)

    # Single-model reject option: best single model's calibrated probability, thresholds tuned on the same cost objective.
    bi = bundle.model_names.index(best_name)
    Pcal_single = np.column_stack([bundle.models[best_name].calibrator.predict_proba(
        bundle.models[best_name].raw_scores(bundle.featurizers[bundle.models[best_name].family].transform(cal_df)))])
    single = DecisionFusion([best_name], FusionConfig.from_costs(**COSTS, delta_max=1.0, mu_max=0.5, weighting_lambda=0.0))
    variants[f"Single-model reject option ({best_name})"] = single.fuse(P_test[:, [bi]], None)

    rows = []
    for name, out in variants.items():
        s = fusion_summary(y_test, out.decision, out.p_fused)
        s["variant"] = name
        s["expected_cost_per_email"] = fusion_cost(y_test, out.decision)
        rows.append(s)
    fus_df = pd.DataFrame(rows)[["variant", "n", "coverage", "review_rate", "n_review", "auto_HAM", "auto_SPAM",
                                 "false_positives_auto", "false_negatives_auto", "accuracy_on_decided",
                                 "accuracy_review_as_error", "spam_in_review", "ham_in_review",
                                 "forced_accuracy_P_ge_0.5", "expected_cost_per_email"]]
    # reference rows: each plain single model (no reject option)
    print("\n==== Fusion (HAM / SPAM / REVIEW) on TEST ====")
    print(fus_df.round(4).to_string(index=False))
    fus_df.to_csv(RESULTS_DIR / "aurora_fusion_results.csv", index=False)
    print("\nTuned fusion config (from calibration split only):", cfg.as_dict())
    print("Reliability weights:", dict(zip(bundle.model_names, np.round(bundle.fusion.weights, 3))))
    main_out = variants["AURORA fusion (tuned config)"]
    print("Review-reason counts:", pd.Series([",".join(r) for r in main_out.reasons]).value_counts().to_dict())

    # ---- risk-coverage curve: symmetric confidence threshold, fused vs best single model (descriptive, on test) ----
    curve = []
    Pb = P_test[:, bi]
    for c in np.linspace(0, 0.99, 34):
        for lab, p in (("fusion", main_out.p_fused), (f"single:{best_name}", Pb)):
            dec = np.where(p >= (1 + c) / 2, 1, np.where(p <= (1 - c) / 2, 0, -1))
            m = dec >= 0
            curve.append({"method": lab, "min_confidence": c, "coverage": m.mean(),
                          "errors_on_decided": int((dec[m] != y_test[m]).sum()),
                          "accuracy_on_decided": float((dec[m] == y_test[m]).mean()) if m.any() else np.nan})
    pd.DataFrame(curve).to_csv(RESULTS_DIR / "aurora_risk_coverage.csv", index=False)

    # ---- per-dataset metrics ----------------------------------------------------------------------
    pd_rows = []
    for ds, g in test_df.groupby("dataset"):
        idx = g.index.to_numpy()
        for i, name in enumerate(bundle.model_names):
            m = binary_metrics(y_test[idx], (scored["raw"][idx, i] > 0).astype(int))
            pd_rows.append({"dataset": ds, "model": name, "n_test": len(idx), **{k: m[k] for k in ("accuracy", "f1_spam", "false_positives", "false_negatives")}})
        s = fusion_summary(y_test[idx], main_out.decision[idx], main_out.p_fused[idx])
        pd_rows.append({"dataset": ds, "model": "AURORA fusion (decided only)", "n_test": len(idx), "accuracy": s["accuracy_on_decided"],
                        "f1_spam": np.nan, "false_positives": s["false_positives_auto"], "false_negatives": s["false_negatives_auto"]})
    pd.DataFrame(pd_rows).to_csv(RESULTS_DIR / "per_dataset_metrics.csv", index=False)

    # ---- baseline on the same split ---------------------------------------------------------------
    base = evaluate_baseline(train_df, test_df)
    base.to_csv(RESULTS_DIR / "baseline_on_aurora_split.csv", index=False)
    print("\n==== Original baseline configuration re-run on the AURORA test split ====")
    print(base[["model", "accuracy", "acc_ci_low", "acc_ci_high", "precision_spam", "recall_spam", "f1_spam", "false_positives", "false_negatives"]].round(4).to_string(index=False))
    print("(Historical results in model_comparison.csv - 95.93% / 96.59% on the original split - are unchanged.)")

    # ---- ablation ---------------------------------------------------------------------------------------
    abl_rows = []
    if not args.skip_ablation:
        print("\n==== Feature-set ablation (same split, same models, no per-set tuning) ====")
        for fs in FEATURE_SETS:
            if fs == args.feature_set:
                b, sc = bundle, scored
            else:
                print(f" training feature set '{fs}' ...")
                b = train_all(train_df, cal_df, fs, args.seed, args.n_jobs, tune_fusion=False, verbose=False)
                sc = b.score(test_df)
            fused = b.fusion.fuse(sc["prob"], None, FusionConfig(risk_guard=None))
            for i, name in enumerate(b.model_names):
                pred = (sc["raw"][:, i] > 0).astype(int)
                m = binary_metrics(y_test, pred, sc["raw"][:, i])
                abl_rows.append({"feature_set": fs, "model": name, **{k: m[k] for k in ("accuracy", "f1_spam", "roc_auc", "false_positives", "false_negatives")}})
            fp = (fused.p_fused >= 0.5).astype(int)
            m = binary_metrics(y_test, fp, fused.p_fused)
            abl_rows.append({"feature_set": fs, "model": "Fusion (P>=0.5, forced)", **{k: m[k] for k in ("accuracy", "f1_spam", "roc_auc", "false_positives", "false_negatives")}})
        abl = pd.DataFrame(abl_rows)
        abl.to_csv(RESULTS_DIR / "aurora_ablation.csv", index=False)
        print(abl.pivot(index="model", columns="feature_set", values="accuracy")[list(FEATURE_SETS)].round(4).to_string())

    # ---- predictions + plots ----------------------------------------------------------------------------
    pred_df = test_df[["dataset", "source_id", "label", "has_headers", "risk"]].copy()
    for i, name in enumerate(bundle.model_names):
        pred_df[f"p_{name}"] = P_test[:, i]
    pred_df["p_fused"], pred_df["disagreement"] = main_out.p_fused, main_out.disagreement
    pred_df["minority_fraction"], pred_df["decision"] = main_out.minority_fraction, main_out.decision
    pred_df["reasons"] = [",".join(r) for r in main_out.reasons]
    pred_df.to_csv(RESULTS_DIR / "predictions_test.csv", index=False)

    comparison_plot(comp.sort_values("accuracy"), RESULTS_DIR / "aurora_model_comparison.png",
                    "AURORA-Mail: six algorithms on the held-out test split")
    confusion_grid(y_test, {n: (scored["raw"][:, i] > 0).astype(int) for i, n in enumerate(bundle.model_names)} |
                   {"Fusion (P>=0.5, forced)": (main_out.p_fused >= 0.5).astype(int)}, RESULTS_DIR / "aurora_confusion_matrices.png")
    fusion_outcome_plot(y_test, main_out.decision, RESULTS_DIR / "aurora_fusion_outcomes.png")
    reliability_plot(y_test, {n: P_test[:, i] for i, n in enumerate(bundle.model_names)} | {"Fused": main_out.p_fused},
                     RESULTS_DIR / "aurora_reliability.png")

    # ---- save models + metadata ------------------------------------------------------------------------
    metadata = {
        "method": "AURORA-Mail", "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": args.seed,
        "datasets_used": sorted(df["dataset"].unique()), "n_emails": int(len(df)),
        "split_sizes": {"train": len(train_df), "calibration": len(cal_df), "test": len(test_df)},
        "split_counts": split_counts.reset_index().to_dict("records"),
        "selected_best_single_model_by_test_accuracy": best_name,
        "cost_model": COSTS, "numpy": np.__version__, "pandas": pd.__version__, "platform": platform.platform(),
        "train_seconds_total": round(time.perf_counter() - t_start, 1),
    }
    save_bundle(bundle, metadata, MODEL_DIR)
    (RESULTS_DIR / "run_summary.json").write_text(json.dumps({**metadata, "fusion_config": cfg.as_dict(),
        "fusion_weights": dict(zip(bundle.model_names, map(float, bundle.fusion.weights))), "tuning": bundle.tuning}, indent=2, default=str))
    print(f"\nSaved models to {MODEL_DIR} and results to {RESULTS_DIR}  (total {time.perf_counter() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
