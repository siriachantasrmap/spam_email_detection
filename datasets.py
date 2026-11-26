"""Dataset loaders for SpamAssassin, Enron-Spam and CSDMC2010 + unified builder.

Design rules
------------
* One loader per corpus; formats are NOT assumed to be identical.
* Labels are normalised to the strings "ham" / "spam".
* Malformed/empty messages are counted and skipped (never silently invented).
* Nothing is ever synthesised: if a corpus is not present on disk the loader
  reports ``available=False`` and the pipeline continues with the others.
* Duplicates are removed within and across datasets; texts that appear with
  conflicting labels are removed entirely (label noise).
* Every row keeps its ``dataset`` and ``source_id`` for per-dataset evaluation.
* Near-duplicate "template" groups (``group_id``) are computed so that the
  train/calibration/test split can keep campaigns together (leakage control).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

from .config import AURORA_DATA_DIR, DATA_DIR, UNIFIED_CSV
from .lexicons import total_hits
from .parsing import RECORD_DEFAULTS, parse_email_bytes, record_from_text

SPAMASSASSIN = "SpamAssassin"
ENRON = "Enron-Spam"
CSDMC = "CSDMC2010"
DATASET_ORDER = (SPAMASSASSIN, ENRON, CSDMC)  # priority when resolving cross-dataset duplicates

DATASET_INFO: Dict[str, Dict[str, str]] = {
    SPAMASSASSIN: {
        "source": "https://spamassassin.apache.org/old/publiccorpus/",
        "expected_layout": "data/20030228_easy_ham/easy_ham/*  and  data/20030228_spam_2/spam_2/*  (raw RFC-822 files; "
                           "easy_ham_2, hard_ham and spam are also picked up if present)",
        "has_headers": "yes (raw messages)",
    },
    ENRON: {
        "source": "https://www2.aueb.gr/users/ion/data/enron-spam/  (Metsis, Androutsopoulos, Paliouras, CEAS 2006)",
        "expected_layout": "data/enron_spam/enron1 ... enron6, each containing ham/ and spam/ folders of .txt files "
                           "(pre-processed release: 'Subject: ...' line + body, no other headers). "
                           "A CSV export with subject/message/label columns is also accepted.",
        "has_headers": "no (pre-processed release carries only the subject line)",
    },
    CSDMC: {
        "source": "CSDMC2010 SPAM corpus (ICONIP 2010 data-mining competition; historically hosted at csmining.org - "
                  "confirm the current download location)",
        "expected_layout": "data/csdmc2010/TRAINING/*.eml  and  data/csdmc2010/SPAMTrain.label  "
                           "(lines of '<label> <filename>')",
        "has_headers": "yes (raw .eml messages)",
    },
}


@dataclass
class LoadReport:
    dataset: str
    available: bool = False
    source_path: str = ""
    files_seen: int = 0
    loaded: int = 0
    malformed: int = 0
    empty: int = 0
    skipped_other: int = 0
    notes: List[str] = field(default_factory=list)

    def as_dict(self):
        return asdict(self)


# ----------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------
_DOC_SUFFIXES = {".txt", ".md", ".html", ".htm", ".pdf", ".csv", ".py", ".sh", ".label", ".json"}
_SKIP_NAMES = {"cmds", "readme", "readme.txt", "license", "index", "index.html"}


def _empty_frame() -> pd.DataFrame:
    cols = ["dataset", "source_id", "label"] + list(RECORD_DEFAULTS.keys())
    return pd.DataFrame(columns=cols)


def _read_bytes(path: Path) -> Optional[bytes]:
    try:
        return path.read_bytes()
    except OSError:
        return None


def _rows_to_frame(rows: List[dict]) -> pd.DataFrame:
    if not rows:
        return _empty_frame()
    df = pd.DataFrame(rows)
    return df


def _make_row(dataset: str, source_id: str, label: str, record: dict) -> dict:
    row = {"dataset": dataset, "source_id": source_id, "label": label}
    row.update(record)
    return row


# ----------------------------------------------------------------------------------------
# SpamAssassin
# ----------------------------------------------------------------------------------------
_SA_DIR_LABEL = {
    "easy_ham": "ham", "easy_ham_2": "ham", "hard_ham": "ham", "spam": "spam", "spam_2": "spam",
}


def _find_spamassassin_dirs(data_dir: Path) -> List[Tuple[Path, str]]:
    found = []
    if not data_dir.exists():
        return found
    for path in sorted(data_dir.rglob("*")):
        if not path.is_dir():
            continue
        name = path.name.lower()
        if name not in _SA_DIR_LABEL:
            continue
        parent = path.parent.name.lower()
        # Avoid picking up Enron's ham/spam folders: require a SpamAssassin-style parent.
        if re.match(r"^\d{8}_", parent) or "spamassassin" in str(path).lower() or path.parent == data_dir:
            found.append((path, _SA_DIR_LABEL[name]))
    return found


def load_spamassassin(data_dir: Path = DATA_DIR) -> Tuple[pd.DataFrame, LoadReport]:
    report = LoadReport(SPAMASSASSIN)
    dirs = _find_spamassassin_dirs(Path(data_dir))
    if not dirs:
        report.notes.append("SpamAssassin folders not found. See DATASET_INFO for the expected layout.")
        return _empty_frame(), report
    report.available = True
    report.source_path = "; ".join(str(d.relative_to(data_dir)) for d, _ in dirs)
    rows: List[dict] = []
    for folder, label in dirs:
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            report.files_seen += 1
            if path.name.startswith(".") or path.name.lower() in _SKIP_NAMES or path.suffix.lower() in _DOC_SUFFIXES:
                report.skipped_other += 1  # e.g. the 'cmds' shell script shipped inside each folder
                continue
            raw = _read_bytes(path)
            if raw is None:
                report.malformed += 1
                continue
            try:
                record = parse_email_bytes(raw)
            except Exception:
                report.malformed += 1
                continue
            if not (record["subject"] + record["body"]).strip():
                report.empty += 1
                continue
            rows.append(_make_row(SPAMASSASSIN, f"{folder.name}/{path.name}", label, record))
            report.loaded += 1
    if report.skipped_other:
        report.notes.append(f"Skipped {report.skipped_other} non-email file(s) (e.g. 'cmds').")
    return _rows_to_frame(rows), report


# ----------------------------------------------------------------------------------------
# Enron-Spam
# ----------------------------------------------------------------------------------------
_RAW_HEADER_RE = re.compile(rb"^(From |Received:|Return-Path:|Message-ID:|MIME-Version:|X-Mailer:)", re.IGNORECASE | re.MULTILINE)


def _decode_text(raw: bytes) -> str:
    for enc in ("utf-8", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _parse_enron_file(raw: bytes) -> dict:
    """Pre-processed Enron-Spam: first line 'Subject: ...', rest is body. Raw-style files go through the full parser."""
    if _RAW_HEADER_RE.search(raw[:2000]):
        return parse_email_bytes(raw)
    text = _decode_text(raw)
    lines = text.splitlines()
    subject, body_start = "", 0
    if lines and lines[0].lower().startswith("subject:"):
        subject = lines[0][len("subject:"):].strip()
        body_start = 1
    body = "\n".join(lines[body_start:]).strip()
    return record_from_text(subject, body)


def _find_enron_dirs(data_dir: Path) -> List[Tuple[Path, str]]:
    found = []
    if not data_dir.exists():
        return found
    for path in sorted(data_dir.rglob("*")):
        if path.is_dir() and path.name.lower() in ("ham", "spam") and re.search(r"enron", str(path.parent).lower()):
            found.append((path, path.name.lower()))
    return found


def _find_enron_csvs(data_dir: Path) -> List[Path]:
    out = []
    if data_dir.exists():
        for path in sorted(data_dir.rglob("*.csv")):
            if "enron" in path.name.lower() or "enron" in str(path.parent).lower():
                out.append(path)
    return out


def _first_col(df: pd.DataFrame, names: Iterable[str]) -> Optional[str]:
    lowered = {c.lower(): c for c in df.columns}
    for n in names:
        if n in lowered:
            return lowered[n]
    return None


def _load_enron_csv(path: Path, report: LoadReport, rows: List[dict]) -> None:
    try:
        df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace")
    except Exception as exc:  # pragma: no cover - depends on user file
        report.notes.append(f"Could not read {path.name}: {exc}")
        return
    subj_col = _first_col(df, ["subject"])
    body_col = _first_col(df, ["message", "body", "text"])
    label_col = _first_col(df, ["label_text", "spam/ham", "class", "category", "label"])
    if body_col is None or label_col is None:
        report.notes.append(f"{path.name}: needs a message/body/text column and a label column; skipped.")
        return
    for i, rec in df.iterrows():
        report.files_seen += 1
        raw_label = str(rec[label_col]).strip().lower()
        if raw_label in ("spam", "1", "1.0"):
            label = "spam"
        elif raw_label in ("ham", "0", "0.0"):
            label = "ham"
        else:
            report.skipped_other += 1
            continue
        if label_col == "label" and raw_label in ("1", "0", "1.0", "0.0"):
            if "numeric-label" not in " ".join(report.notes):
                report.notes.append(f"{path.name}: numeric label assumed 1=spam, 0=ham (numeric-label convention); verify.")
        subject = "" if subj_col is None or pd.isna(rec[subj_col]) else str(rec[subj_col])
        body = "" if pd.isna(rec[body_col]) else str(rec[body_col])
        record = record_from_text(subject, body)
        if not (record["subject"] + record["body"]).strip():
            report.empty += 1
            continue
        rows.append(_make_row(ENRON, f"{path.name}#{i}", label, record))
        report.loaded += 1


def load_enron_spam(data_dir: Path = DATA_DIR) -> Tuple[pd.DataFrame, LoadReport]:
    report = LoadReport(ENRON)
    data_dir = Path(data_dir)
    dirs, csvs = _find_enron_dirs(data_dir), _find_enron_csvs(data_dir)
    if not dirs and not csvs:
        report.notes.append("Enron-Spam not found. See DATASET_INFO for the download source and layout.")
        return _empty_frame(), report
    report.available = True
    rows: List[dict] = []
    if dirs:
        report.source_path = "; ".join(str(d.relative_to(data_dir)) for d, _ in dirs)
        conflicts = 0
        for folder, label in dirs:
            for path in sorted(folder.rglob("*")):
                if not path.is_file() or path.name.startswith("."):
                    continue
                report.files_seen += 1
                name = path.name.lower()
                if ".ham." in name and label != "ham" or ".spam." in name and label != "spam":
                    conflicts += 1
                    continue
                raw = _read_bytes(path)
                if raw is None:
                    report.malformed += 1
                    continue
                try:
                    record = _parse_enron_file(raw)
                except Exception:
                    report.malformed += 1
                    continue
                if not (record["subject"] + record["body"]).strip():
                    report.empty += 1
                    continue
                rows.append(_make_row(ENRON, str(path.relative_to(data_dir)), label, record))
                report.loaded += 1
        if conflicts:
            report.notes.append(f"Dropped {conflicts} file(s) whose file-name label contradicted their folder label.")
    elif csvs:
        report.source_path = "; ".join(str(c.relative_to(data_dir)) for c in csvs)
        for csv_path in csvs:
            _load_enron_csv(csv_path, report, rows)
    if report.loaded:
        report.notes.append("Enron-Spam provides subject + body only: header/sender analysis is NOT available for these rows.")
    return _rows_to_frame(rows), report


# ----------------------------------------------------------------------------------------
# CSDMC2010
# ----------------------------------------------------------------------------------------
def _find_csdmc_label_files(data_dir: Path) -> List[Path]:
    if not data_dir.exists():
        return []
    return sorted(p for p in data_dir.rglob("*") if p.is_file() and p.name.lower() in ("spamtrain.label", "spamtrain.txt"))


def load_csdmc2010(data_dir: Path = DATA_DIR, spam_label_value="auto") -> Tuple[pd.DataFrame, LoadReport]:
    """Load CSDMC2010.

    ``spam_label_value`` is the numeric value in SPAMTrain.label that means SPAM (0 or 1).
    Published descriptions of this file disagree, so the default ``"auto"`` infers it from the
    messages themselves (mean spam-lexicon hits per class) and cross-checks the result against
    class balance (spam is the minority class in this corpus). If the two disagree the loader
    raises instead of guessing; pass 0 or 1 explicitly after checking a few messages by hand.
    """
    report = LoadReport(CSDMC)
    data_dir = Path(data_dir)
    label_files = _find_csdmc_label_files(data_dir)
    if not label_files:
        report.notes.append("CSDMC2010 not found. See DATASET_INFO for the download source and layout.")
        return _empty_frame(), report
    label_file = label_files[0]
    base = label_file.parent
    email_dir = next((p for p in (base / "TRAINING", base / "training", base) if p.is_dir()), base)
    report.available = True
    report.source_path = str(label_file.parent.relative_to(data_dir))

    entries: List[Tuple[int, Path]] = []
    for line in label_file.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split()
        if len(parts) != 2 or parts[0] not in ("0", "1"):
            if line.strip():
                report.malformed += 1
            continue
        entries.append((int(parts[0]), email_dir / parts[1]))
        report.files_seen += 1

    parsed: List[Tuple[int, str, dict]] = []
    for value, path in entries:
        raw = _read_bytes(path) if path.is_file() else None
        if raw is None:
            report.malformed += 1
            continue
        try:
            record = parse_email_bytes(raw)
        except Exception:
            report.malformed += 1
            continue
        if not (record["subject"] + record["body"]).strip():
            report.empty += 1
            continue
        parsed.append((value, path.name, record))
    if not parsed:
        report.notes.append("CSDMC2010 label file found but no readable messages.")
        return _empty_frame(), report

    values = {v for v, _, _ in parsed}
    if spam_label_value == "auto":
        if values != {0, 1}:
            raise ValueError("CSDMC2010: need both label values present to infer which one means spam; pass spam_label_value=0|1.")
        hits = {v: [] for v in (0, 1)}
        for v, _, rec in parsed:
            hits[v].append(total_hits(rec["subject"] + "\n" + rec["body"]))
        mean0, mean1 = sum(hits[0]) / len(hits[0]), sum(hits[1]) / len(hits[1])
        by_content = 0 if mean0 > mean1 else 1
        counts = {v: len(hits[v]) for v in (0, 1)}
        minority = None if counts[0] == counts[1] else (0 if counts[0] < counts[1] else 1)
        if abs(mean0 - mean1) < 0.25 or (minority is not None and by_content != minority):
            raise ValueError(
                "CSDMC2010: label convention is ambiguous (spam-lexicon density suggests label "
                f"{by_content} is spam but label {minority} is the minority class; counts={counts}, "
                f"mean lexicon hits={{0: {mean0:.2f}, 1: {mean1:.2f}}}). Inspect a few messages and "
                "call load_csdmc2010(spam_label_value=0 or 1) / pass --csdmc-spam-label."
            )
        spam_value = by_content
        report.notes.append(
            f"Inferred SPAM label value = {spam_value} (lexicon-hit means {{0: {mean0:.2f}, 1: {mean1:.2f}}}, "
            f"class counts {counts}). Verify against the corpus documentation."
        )
    else:
        spam_value = int(spam_label_value)
        report.notes.append(f"SPAM label value set explicitly to {spam_value}.")

    rows = [
        _make_row(CSDMC, name, "spam" if v == spam_value else "ham", rec) for v, name, rec in parsed
    ]
    report.loaded = len(rows)
    return _rows_to_frame(rows), report


# ----------------------------------------------------------------------------------------
# Unified dataset
# ----------------------------------------------------------------------------------------
def normalise_text(subject: str, body: str) -> str:
    text = f"{subject}\n{body}".lower()
    return re.sub(r"\s+", " ", text).strip()


def _hash(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", errors="replace")).hexdigest()


_URL_TOKEN = re.compile(r"(?i)(?:https?://|www\.)\S+")


def template_key(subject: str, body: str) -> str:
    """Coarse near-duplicate key: digits and URLs masked, only the leading 400 chars used."""
    text = normalise_text(subject, body)[:400]
    text = _URL_TOKEN.sub("URL", text)
    text = re.sub(r"\d+", "0", text)
    text = re.sub(r"[^a-z0]+", " ", text).strip()
    return _hash(text)


def clean_and_deduplicate(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Normalise labels, handle missing values, remove duplicates and label conflicts."""
    stats: Dict[str, object] = {"rows_loaded": int(len(df))}
    if df.empty:
        return df, stats
    df = df.copy()
    for col in ("subject", "body", "from_header", "reply_to_header", "return_path_header", "to_header",
                "message_id", "date_header", "source_id"):
        df[col] = df[col].fillna("").astype(str)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    bad_label = ~df["label"].isin(["ham", "spam"])
    stats["dropped_bad_label"] = int(bad_label.sum())
    df = df[~bad_label]

    df["urls"] = df["urls"].apply(lambda u: u if isinstance(u, list) else [])
    for col in ("n_anchors", "n_href_mismatch", "n_received"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    for col in ("has_html", "html_only", "x_mailer", "has_headers"):
        df[col] = df[col].fillna(False).astype(bool)

    df["norm_key"] = [_hash(normalise_text(s, b)) for s, b in zip(df["subject"], df["body"])]
    empty = df["norm_key"] == _hash("")
    stats["dropped_empty_text"] = int(empty.sum())
    df = df[~empty]

    # Conflicting labels for identical text -> remove every copy.
    nunique = df.groupby("norm_key")["label"].nunique()
    conflict_keys = set(nunique[nunique > 1].index)
    stats["dropped_label_conflicts"] = int(df["norm_key"].isin(conflict_keys).sum())
    df = df[~df["norm_key"].isin(conflict_keys)]

    # Exact duplicates: keep the highest-priority dataset's copy (within-dataset: first occurrence).
    priority = {name: i for i, name in enumerate(DATASET_ORDER)}
    df = df.assign(_prio=df["dataset"].map(priority).fillna(len(priority))).sort_values(
        ["_prio", "source_id"], kind="stable"
    )
    before = len(df)
    df_first = df.drop_duplicates(subset="norm_key", keep="first")
    stats["dropped_exact_duplicates"] = int(before - len(df_first))
    # How many of those were cross-dataset (kept copy and dropped copy in different datasets)?
    dup_mask = df.duplicated(subset="norm_key", keep=False)
    cross = df[dup_mask].groupby("norm_key")["dataset"].nunique()
    stats["cross_dataset_duplicate_texts"] = int((cross > 1).sum())
    df = df_first.drop(columns="_prio").reset_index(drop=True)

    df["group_id"] = [template_key(s, b) for s, b in zip(df["subject"], df["body"])]
    stats["rows_after_cleaning"] = int(len(df))
    stats["template_groups"] = int(df["group_id"].nunique())
    stats["rows_in_multi_member_groups"] = int(df.duplicated("group_id", keep=False).sum())
    return df, stats


def dataset_status(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Which corpora are present on disk (without parsing them)."""
    data_dir = Path(data_dir)
    present = {
        SPAMASSASSIN: bool(_find_spamassassin_dirs(data_dir)),
        ENRON: bool(_find_enron_dirs(data_dir) or _find_enron_csvs(data_dir)),
        CSDMC: bool(_find_csdmc_label_files(data_dir)),
    }
    rows = []
    for name in DATASET_ORDER:
        info = DATASET_INFO[name]
        rows.append({
            "dataset": name, "available": present[name], "headers": info["has_headers"],
            "expected_layout": info["expected_layout"], "source": info["source"],
        })
    return pd.DataFrame(rows)


def build_unified_dataset(data_dir: Path = DATA_DIR, csdmc_spam_label="auto",
                          datasets: Optional[Iterable[str]] = None):
    """Load every available corpus and return (clean_df, per-dataset reports, cleaning stats)."""
    wanted = set(datasets) if datasets else set(DATASET_ORDER)
    frames, reports = [], []
    loaders = {
        SPAMASSASSIN: lambda: load_spamassassin(data_dir),
        ENRON: lambda: load_enron_spam(data_dir),
        CSDMC: lambda: load_csdmc2010(data_dir, csdmc_spam_label),
    }
    for name in DATASET_ORDER:
        if name not in wanted:
            continue
        frame, rep = loaders[name]()
        reports.append(rep)
        if not frame.empty:
            frames.append(frame)
    if not frames:
        raise FileNotFoundError(
            "No dataset could be loaded. Place at least one corpus under data/ (see DATASET_INFO / README)."
        )
    df, stats = clean_and_deduplicate(pd.concat(frames, ignore_index=True))
    return df, reports, stats


def save_unified(df: pd.DataFrame, path: Path = UNIFIED_CSV) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["urls"] = out["urls"].apply(lambda u: "\n".join(u))
    out.to_csv(path, index=False, encoding="utf-8")
    return path


def read_unified(path: Path = UNIFIED_CSV) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run prepare_multidataset.py first.")
    df = pd.read_csv(path, keep_default_na=False, dtype=str)
    for col in ("n_anchors", "n_href_mismatch", "n_received"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    for col in ("has_html", "html_only", "x_mailer", "has_headers"):
        df[col] = df[col].str.lower().eq("true")
    df["urls"] = df["urls"].apply(lambda s: [u for u in s.split("\n") if u])
    return df
