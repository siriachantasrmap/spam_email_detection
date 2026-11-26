"""Leave-one-dataset-out (cross-dataset) evaluation for AURORA-Mail.

For each dataset D: train on all OTHER datasets (80% train / 20% calibration, grouped split), then test on
ALL of D. This measures cross-corpus generalisation, which a random split cannot.

Requires at least two corpora in data/aurora/unified_emails.csv. With only one corpus this script exits
with an explanatory message and produces no numbers (it never fabricates a result).
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from aurora.config import RESULTS_DIR, SEED
from aurora.datasets import read_unified
from aurora.evaluation import binary_metrics, fusion_summary
from aurora.features import add_engineered_columns, risk_scores
from aurora.fusion import FusionConfig
from aurora.training import label_array, train_all


def main():
    df = read_unified()
    datasets = sorted(df["dataset"].unique())
    if len(datasets) < 2:
        print(f"Only one dataset available ({datasets}). Cross-dataset evaluation needs >= 2 corpora.\n"
              "Add Enron-Spam and/or CSDMC2010 under data/ (see README), run prepare_multidataset.py, "
              "then rerun this script.")
        return
    df = add_engineered_columns(df)
    df["risk"] = risk_scores(df)
    rows, fus_rows = [], []
    for held in datasets:
        test = df[df["dataset"] == held].reset_index(drop=True)
        rest = df[df["dataset"] != held].reset_index(drop=True)
        if test["label"].nunique() < 2 or len(rest) < 200:
            print(f"Skipping {held}: needs both classes in the held-out set and >=200 training emails.")
            continue
        strata = rest["label"].to_numpy()
        skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        folds = [te for _, te in skf.split(np.zeros(len(rest)), strata, rest["group_id"].to_numpy())]
        cal, train = rest.iloc[folds[0]].reset_index(drop=True), rest.iloc[np.concatenate(folds[1:])].reset_index(drop=True)
        # leakage guard: drop held-out texts that also appear in the training corpora
        test = test[~test["norm_key"].isin(set(rest["norm_key"]))].reset_index(drop=True)
        print(f"\nHeld-out {held}: train on {sorted(train['dataset'].unique())} ({len(train)}), test {len(test)}")
        bundle = train_all(train, cal, "full", SEED, verbose=False)
        sc = bundle.score(test)
        y = label_array(test)
        for i, name in enumerate(bundle.model_names):
            m = binary_metrics(y, (sc["raw"][:, i] > 0).astype(int), sc["raw"][:, i])
            rows.append({"held_out": held, "model": name, **{k: m[k] for k in ("accuracy", "precision_spam", "recall_spam", "f1_spam", "roc_auc", "false_positives", "false_negatives")}})
        out = bundle.fusion.fuse(sc["prob"], test["risk"].to_numpy(), bundle.fusion.config)
        s = fusion_summary(y, out.decision, out.p_fused)
        s["held_out"] = held
        fus_rows.append(s)
    if rows:
        pd.DataFrame(rows).to_csv(RESULTS_DIR / "cross_dataset_models.csv", index=False)
        pd.DataFrame(fus_rows).to_csv(RESULTS_DIR / "cross_dataset_fusion.csv", index=False)
        print(pd.DataFrame(rows).round(4).to_string(index=False))
        print(pd.DataFrame(fus_rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
