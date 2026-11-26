# Spam Email Detection (baseline) + AURORA-Mail (upgrade)

Original project: SpamAssassin, TF-IDF, Multinomial NB and Logistic Regression, Streamlit app. **All original files
and historical results are preserved.** `app.py` now has a sidebar switch: *AURORA-Mail (proposed)* or the original
*Baseline: TF-IDF + Logistic Regression*.

## Run
```
pip install -r requirements.txt
python prepare_multidataset.py      # builds data/aurora/unified_emails.csv from whatever corpora are in data/
python train_aurora.py              # trains 6 models, calibrates, fuses, evaluates, saves models/aurora + results/aurora
python cross_dataset_eval.py        # leave-one-dataset-out (needs >= 2 corpora)
python -m unittest discover -s tests -v
streamlit run app.py
```
Pre-trained models (scikit-learn 1.9.1) and results from a SpamAssassin-only run are included. Re-run
`train_aurora.py` locally if your scikit-learn version differs (the app warns about a mismatch).

Adding Enron-Spam / CSDMC2010: see `data/README_DATASETS.md`. Method, formulas, results and limitations:
`docs/AURORA_Mail_Methodology.md`.
