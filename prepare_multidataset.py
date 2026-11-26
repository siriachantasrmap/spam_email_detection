"""Build the unified multi-dataset corpus for AURORA-Mail.

Usage:  python prepare_multidataset.py [--csdmc-spam-label 0|1|auto] [--datasets SpamAssassin Enron-Spam CSDMC2010]

Loads every corpus that is present under data/ (SpamAssassin, Enron-Spam, CSDMC2010), normalises labels,
removes malformed/duplicate emails and writes data/aurora/unified_emails.csv. Missing corpora are reported
with download instructions; the pipeline continues with whatever is available. Nothing is synthesised.
The original data/emails.csv used by the baseline scripts is left untouched.
"""
import argparse
import json

import pandas as pd

from aurora.config import DATA_DIR, RESULTS_DIR, UNIFIED_CSV
from aurora.datasets import DATASET_INFO, build_unified_dataset, dataset_status, save_unified


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csdmc-spam-label", default="auto", help="0, 1 or auto (infer from content; verify!)")
    ap.add_argument("--datasets", nargs="*", default=None)
    args = ap.parse_args()
    spam_label = args.csdmc_spam_label if args.csdmc_spam_label == "auto" else int(args.csdmc_spam_label)

    print("Dataset availability under", DATA_DIR)
    status = dataset_status(DATA_DIR)
    for _, r in status.iterrows():
        mark = "FOUND  " if r["available"] else "MISSING"
        print(f"  [{mark}] {r['dataset']}")
        if not r["available"]:
            print(f"            download : {r['source']}")
            print(f"            put it in: {r['expected_layout']}")

    df, reports, stats = build_unified_dataset(DATA_DIR, spam_label, args.datasets)
    print("\nPer-dataset loading report")
    for rep in reports:
        d = rep.as_dict()
        print(f"  {d['dataset']:<13s} available={d['available']!s:<5} seen={d['files_seen']:<6} loaded={d['loaded']:<6} "
              f"malformed={d['malformed']} empty={d['empty']} skipped_other={d['skipped_other']}")
        for note in d["notes"]:
            print("      -", note)

    print("\nCleaning / leakage controls")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    summary = (df.groupby(["dataset", "label"]).size().unstack(fill_value=0))
    summary["total"] = summary.sum(axis=1)
    summary["emails_with_headers"] = df.groupby("dataset")["has_headers"].sum()
    print("\nUnified dataset\n", summary.to_string())

    path = save_unified(df, UNIFIED_CSV)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "availability": status.to_dict("records"),
        "load_reports": [r.as_dict() for r in reports],
        "cleaning": stats,
        "unified_summary": summary.reset_index().to_dict("records"),
        "dataset_info": DATASET_INFO,
    }
    (RESULTS_DIR / "dataset_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"\nSaved {len(df)} emails to {path}")
    print(f"Saved dataset report to {RESULTS_DIR / 'dataset_report.json'}")


if __name__ == "__main__":
    main()
