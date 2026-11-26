# Datasets for AURORA-Mail

The pipeline uses whichever of these corpora are present. It never invents records; a missing corpus is
reported and skipped. Put the extracted files here, then run `python prepare_multidataset.py`.

| Corpus | Source | Expected location | Headers? |
|---|---|---|---|
| SpamAssassin Public Corpus | https://spamassassin.apache.org/old/publiccorpus/ | `data/20030228_easy_ham/easy_ham/`, `data/20030228_spam_2/spam_2/` (already in this project; `easy_ham_2`, `hard_ham`, `spam` are also picked up) | yes |
| Enron-Spam (Metsis et al., CEAS 2006) | https://www2.aueb.gr/users/ion/data/enron-spam/ | `data/enron_spam/enron1 … enron6/{ham,spam}/*.txt` (pre-processed release). A CSV with subject/message/label columns is also accepted. | **no** (subject + body only) |
| CSDMC2010 SPAM | ICONIP 2010 data-mining competition; historically at csmining.org (confirm current host) | `data/csdmc2010/TRAINING/*.eml` and `data/csdmc2010/SPAMTrain.label` | yes |

Notes
* **CSDMC2010 label convention.** Published descriptions of `SPAMTrain.label` disagree about whether `0` or `1`
  means spam. The loader infers it from message content and class balance and refuses to continue if the two
  disagree. Verify with `python prepare_multidataset.py --csdmc-spam-label 0` (or `1`) after reading a few messages.
* **Enron-Spam has no sender/header fields**, so sender/header analysis is not performed for those rows
  (header features are exactly 0 and the UI says so).
* The original `data/emails.csv` is kept for the baseline scripts and is not modified. It contains two rows that
  are actually SpamAssassin `cmds` shell scripts; the AURORA loader skips those files.
* The Enron-Spam and CSDMC2010 loaders were written from the documented formats and tested on tiny temporary
  format fixtures only; they have **not** been run on the real corpora. Check the printed loading report the first time.
