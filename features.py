"""Multi-source feature extraction: text, URL, and sender/header features.

Honesty rules
-------------
* Header features are computed ONLY when ``record['has_headers']`` is True. For subject+body-only
  sources every header feature is exactly 0 and ``describe_indicators`` reports
  "header analysis not performed". The availability flag itself is deliberately NOT a model
  feature (it would let a classifier learn "which dataset is this" rather than "is it spam").
* All lexicon/risk weights are documented heuristics, not learned quantities.
"""
from __future__ import annotations

import math
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler

from .config import MAX_TEXT_CHARS_CHAR, MAX_TEXT_CHARS_WORD
from .lexicons import lexicon_counts, lexicon_matches
from .parsing import split_addr, _registrable

# ----------------------------------------------------------------------------------------
# constants
# ----------------------------------------------------------------------------------------
URL_SHORTENERS = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly", "adf.ly", "cutt.ly",
    "rebrand.ly", "shorturl.at", "tiny.cc", "rb.gy", "bl.ink", "lnkd.in", "v.gd", "snipurl.com",
}
SUSPICIOUS_TLDS = {"tk", "ml", "ga", "cf", "gq", "xyz", "top", "click", "loan", "work", "men", "icu", "buzz", "rest"}
FREEMAIL = {
    "gmail.com", "googlemail.com", "yahoo.com", "yahoo.co.uk", "yahoo.co.in", "hotmail.com", "outlook.com",
    "live.com", "msn.com", "aol.com", "mail.com", "gmx.com", "gmx.net", "protonmail.com", "icloud.com",
    "yandex.com", "rediffmail.com", "mail.ru", "163.com", "qq.com",
}
_IPV4 = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
_IPV4_OBFUSCATED = re.compile(r"^(?:0x[0-9a-f]+|\d{8,10})$", re.IGNORECASE)
_DOMAINISH = re.compile(r"(?i)\b[a-z0-9][a-z0-9.-]*\.[a-z]{2,}\b")

TEXT_STATS = [
    "subj_len_log", "subj_upper_ratio", "subj_exclaim", "subj_has_re_fwd", "subj_empty", "subj_digit_ratio",
    "body_len_log", "body_words_log", "body_upper_ratio", "body_digit_ratio", "body_nonalnum_ratio",
    "body_exclaim_log", "body_question_log", "body_currency_log", "body_caps_words_ratio",
    "body_repeat_punct_log", "body_avg_word_len", "body_nonascii_ratio", "body_lines_log", "has_html", "html_only",
]
LEXICON = [
    "lex_urgency", "lex_promotional", "lex_credential", "lex_financial", "lex_total_log", "lex_categories_hit",
    "subj_lex_total",
]
URL = [
    "url_count_log", "url_max_len_log", "url_mean_len_log", "url_ip_count", "url_shortener_count",
    "url_max_subdomain_depth", "url_susp_tld_count", "url_at_count", "url_punycode_count",
    "url_hyphen_heavy_count", "url_nonstd_port_count", "url_http_only_ratio", "url_unique_domains_log",
    "href_mismatch_count", "url_density_log",
]
HEADER = [
    "hdr_from_missing", "hdr_from_freemail", "hdr_from_numeric_local", "hdr_reply_to_present",
    "hdr_reply_to_mismatch", "hdr_return_path_mismatch", "hdr_display_name_mismatch", "hdr_msgid_missing",
    "hdr_msgid_domain_mismatch", "hdr_date_missing", "hdr_to_missing", "hdr_received_count_log",
    "hdr_received_zero", "hdr_anomaly_count",
]
GROUPS: Dict[str, List[str]] = {"text_stats": TEXT_STATS, "lexicon": LEXICON, "url": URL, "header": HEADER}
FEATURE_SETS: Dict[str, List[str]] = {
    "tfidf": [],
    "text": ["text_stats", "lexicon"],
    "text_url": ["text_stats", "lexicon", "url"],
    "full": ["text_stats", "lexicon", "url", "header"],
}
FEATURE_PREFIX = "f__"


def engineered_names(feature_set: str) -> List[str]:
    names: List[str] = []
    for group in FEATURE_SETS[feature_set]:
        names.extend(GROUPS[group])
    return names


# ----------------------------------------------------------------------------------------
# URL analysis
# ----------------------------------------------------------------------------------------
def analyse_url(url: str) -> Dict[str, object]:
    candidate = url if re.match(r"(?i)^[a-z][a-z0-9+.-]*://", url) else "http://" + url
    try:
        parsed = urlparse(candidate)
        host = (parsed.hostname or "").lower()
        port = parsed.port
        netloc = parsed.netloc
    except ValueError:
        host, port, netloc = "", None, ""
    labels = [p for p in host.split(".") if p]
    is_ip = bool(_IPV4.match(host) or _IPV4_OBFUSCATED.match(host))
    registrable = _registrable(host) if host and not is_ip else host
    depth = max(0, len(labels) - len(registrable.split("."))) if host and not is_ip else 0
    return {
        "url": url, "host": host, "registrable": registrable, "length": len(url), "is_ip": is_ip,
        "subdomain_depth": depth, "shortener": registrable in URL_SHORTENERS or host in URL_SHORTENERS,
        "susp_tld": bool(labels) and labels[-1] in SUSPICIOUS_TLDS, "has_at": "@" in netloc,
        "punycode": "xn--" in host, "hyphen_heavy": host.count("-") >= 3,
        "nonstd_port": port is not None and port not in (80, 443),
        "http_only": candidate.lower().startswith("http://"),
    }


# ----------------------------------------------------------------------------------------
# per-record features
# ----------------------------------------------------------------------------------------
def _ratio(num: float, den: float) -> float:
    return float(num) / den if den else 0.0


def _text_features(subject: str, body: str, rec: dict) -> Dict[str, float]:
    s, b = subject or "", body or ""
    s_letters = [c for c in s if c.isalpha()]
    b_letters = [c for c in b if c.isalpha()]
    words = re.findall(r"[A-Za-z']+", b)
    caps_words = [w for w in words if len(w) >= 4 and w.isupper()]
    return {
        "subj_len_log": math.log1p(len(s)),
        "subj_upper_ratio": _ratio(sum(c.isupper() for c in s_letters), len(s_letters)),
        "subj_exclaim": float(min(s.count("!"), 5)),
        "subj_has_re_fwd": float(bool(re.match(r"(?i)^\s*(re|fw|fwd)\s*:", s))),
        "subj_empty": float(not s.strip()),
        "subj_digit_ratio": _ratio(sum(c.isdigit() for c in s), len(s)),
        "body_len_log": math.log1p(len(b)),
        "body_words_log": math.log1p(len(words)),
        "body_upper_ratio": _ratio(sum(c.isupper() for c in b_letters), len(b_letters)),
        "body_digit_ratio": _ratio(sum(c.isdigit() for c in b), len(b)),
        "body_nonalnum_ratio": _ratio(sum(not (c.isalnum() or c.isspace()) for c in b), len(b)),
        "body_exclaim_log": math.log1p(b.count("!")),
        "body_question_log": math.log1p(b.count("?")),
        "body_currency_log": math.log1p(sum(b.count(c) for c in "$£€₹")),
        "body_caps_words_ratio": _ratio(len(caps_words), len(words)),
        "body_repeat_punct_log": math.log1p(len(re.findall(r"[!?$*]{2,}", b))),
        "body_avg_word_len": min(_ratio(sum(len(w) for w in words), len(words)), 15.0),
        "body_nonascii_ratio": _ratio(sum(ord(c) > 127 for c in b), len(b)),
        "body_lines_log": math.log1p(b.count("\n") + 1),
        "has_html": float(bool(rec.get("has_html"))),
        "html_only": float(bool(rec.get("html_only"))),
    }


def _lexicon_features(subject: str, body: str) -> Dict[str, float]:
    full = f"{subject}\n{body}"
    counts = lexicon_counts(full)
    subj_total = sum(lexicon_counts(subject or "").values())
    total = sum(counts.values())
    return {
        "lex_urgency": math.log1p(counts["urgency"]),
        "lex_promotional": math.log1p(counts["promotional"]),
        "lex_credential": math.log1p(counts["credential"]),
        "lex_financial": math.log1p(counts["financial_lure"]),
        "lex_total_log": math.log1p(total),
        "lex_categories_hit": float(sum(1 for v in counts.values() if v > 0)),
        "subj_lex_total": math.log1p(subj_total),
    }


def _url_features(urls: Sequence[str], n_words: int, rec: dict) -> Dict[str, float]:
    infos = [analyse_url(u) for u in urls[:200]]
    n = len(infos)
    lengths = [i["length"] for i in infos]
    domains = {i["registrable"] for i in infos if i["registrable"]}
    return {
        "url_count_log": math.log1p(n),
        "url_max_len_log": math.log1p(max(lengths)) if lengths else 0.0,
        "url_mean_len_log": math.log1p(sum(lengths) / n) if n else 0.0,
        "url_ip_count": float(sum(i["is_ip"] for i in infos)),
        "url_shortener_count": float(sum(i["shortener"] for i in infos)),
        "url_max_subdomain_depth": float(min(max((i["subdomain_depth"] for i in infos), default=0), 6)),
        "url_susp_tld_count": float(sum(i["susp_tld"] for i in infos)),
        "url_at_count": float(sum(i["has_at"] for i in infos)),
        "url_punycode_count": float(sum(i["punycode"] for i in infos)),
        "url_hyphen_heavy_count": float(sum(i["hyphen_heavy"] for i in infos)),
        "url_nonstd_port_count": float(sum(i["nonstd_port"] for i in infos)),
        "url_http_only_ratio": _ratio(sum(i["http_only"] for i in infos), n),
        "url_unique_domains_log": math.log1p(len(domains)),
        "href_mismatch_count": float(min(int(rec.get("n_href_mismatch", 0) or 0), 10)),
        "url_density_log": math.log1p(100.0 * n / max(n_words, 1)),
    }


def _header_flags(rec: dict) -> Dict[str, float]:
    """Header features. All exactly 0.0 when the source carries no headers."""
    zero = {name: 0.0 for name in HEADER}
    if not rec.get("has_headers"):
        return zero
    name, addr, domain = split_addr(rec.get("from_header", ""))
    _, _, reply_domain = split_addr(rec.get("reply_to_header", ""))
    _, _, rpath_domain = split_addr(rec.get("return_path_header", ""))
    mid = rec.get("message_id", "") or ""
    mid_domain = mid.rsplit("@", 1)[1].strip("<> \t").lower() if "@" in mid else ""
    local = addr.split("@")[0] if "@" in addr else ""
    reg = _registrable(domain) if domain else ""

    from_missing = float(not addr)
    freemail = float(domain in FREEMAIL)
    numeric_local = float(bool(local) and _ratio(sum(c.isdigit() for c in local), len(local)) > 0.4)
    reply_present = float(bool(rec.get("reply_to_header", "").strip()))
    reply_mismatch = float(bool(reply_domain and reg and _registrable(reply_domain) != reg))
    rpath_mismatch = float(bool(rpath_domain and reg and _registrable(rpath_domain) != reg))
    name_domains = {_registrable(d.lower()) for d in _DOMAINISH.findall(name)}
    name_mismatch = float(bool(name_domains and reg and reg not in name_domains) or ("@" in name and name.lower() != addr))
    msgid_missing = float(not mid.strip())
    msgid_mismatch = float(bool(mid_domain and reg and _registrable(mid_domain) != reg))
    date_missing = float(not (rec.get("date_header", "") or "").strip())
    to_missing = float(not (rec.get("to_header", "") or "").strip())
    n_recv = int(rec.get("n_received", 0) or 0)
    recv_zero = float(n_recv == 0)
    anomalies = (from_missing + reply_mismatch + rpath_mismatch + name_mismatch + msgid_missing +
                 msgid_mismatch + date_missing + to_missing + numeric_local)
    return {
        "hdr_from_missing": from_missing, "hdr_from_freemail": freemail, "hdr_from_numeric_local": numeric_local,
        "hdr_reply_to_present": reply_present, "hdr_reply_to_mismatch": reply_mismatch,
        "hdr_return_path_mismatch": rpath_mismatch, "hdr_display_name_mismatch": name_mismatch,
        "hdr_msgid_missing": msgid_missing, "hdr_msgid_domain_mismatch": msgid_mismatch,
        "hdr_date_missing": date_missing, "hdr_to_missing": to_missing,
        "hdr_received_count_log": math.log1p(n_recv), "hdr_received_zero": recv_zero,
        "hdr_anomaly_count": float(min(anomalies, 6)),
    }


def record_features(rec: dict) -> Dict[str, float]:
    subject, body = rec.get("subject", "") or "", rec.get("body", "") or ""
    urls = rec.get("urls") or []
    n_words = len(re.findall(r"[A-Za-z']+", body))
    feats: Dict[str, float] = {}
    feats.update(_text_features(subject, body, rec))
    feats.update(_lexicon_features(subject, body))
    feats.update(_url_features(urls, n_words, rec))
    feats.update(_header_flags(rec))
    return feats


ALL_FEATURE_NAMES: List[str] = [n for g in GROUPS.values() for n in g]


def add_engineered_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Pre-compute every engineered feature once (columns prefixed ``f__``)."""
    feats = pd.DataFrame([record_features(r) for r in df.to_dict("records")], index=df.index)
    feats = feats[ALL_FEATURE_NAMES]
    feats.columns = [FEATURE_PREFIX + c for c in feats.columns]
    return pd.concat([df.drop(columns=[c for c in feats.columns if c in df.columns]), feats], axis=1)


def _engineered_matrix(df: pd.DataFrame, names: Sequence[str]) -> np.ndarray:
    cols = [FEATURE_PREFIX + n for n in names]
    if all(c in df.columns for c in cols):
        return df[cols].to_numpy(dtype=float)
    feats = pd.DataFrame([record_features(r) for r in df.to_dict("records")])
    return feats[list(names)].to_numpy(dtype=float)


# ----------------------------------------------------------------------------------------
# sklearn-style featurizer
# ----------------------------------------------------------------------------------------
class FeatureBuilder:
    """TF-IDF (word [+ char]) + scaled engineered features. Fit on TRAINING data only.

    family="linear": word (1-2 gram) + character (3-5 gram, word-bounded) TF-IDF + engineered.
                     Used by Naive Bayes, Logistic Regression, Linear SVM, SGD.
    family="tree":   compact word TF-IDF (<=5000 terms) + engineered. Used by Random Forest and
                     Extra Trees, which do not scale to ~10^5 sparse dimensions.
    Engineered features are min-max scaled to [0, 1] (clipped at transform time), which keeps them
    non-negative as required by Multinomial Naive Bayes.
    """

    def __init__(self, feature_set: str = "full", family: str = "linear"):
        if feature_set not in FEATURE_SETS:
            raise ValueError(f"unknown feature_set {feature_set!r}")
        if family not in ("linear", "tree"):
            raise ValueError("family must be 'linear' or 'tree'")
        self.feature_set, self.family = feature_set, family
        self.eng_names = engineered_names(feature_set)

    @staticmethod
    def _texts(df: pd.DataFrame, limit: int) -> List[str]:
        return [(f"{s}\n{b}")[:limit] for s, b in zip(df["subject"], df["body"])]

    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        if self.family == "linear":
            self.word_ = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True,
                                         strip_accents="unicode", dtype=np.float32)
            self.char_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=50000,
                                         sublinear_tf=True, dtype=np.float32)
        else:
            self.word_ = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=5000, sublinear_tf=True,
                                         strip_accents="unicode", dtype=np.float32)
            self.char_ = None
        self.word_.fit(self._texts(df, MAX_TEXT_CHARS_WORD))
        if self.char_ is not None:
            self.char_.fit(self._texts(df, MAX_TEXT_CHARS_CHAR))
        self.scaler_ = None
        if self.eng_names:
            self.scaler_ = MinMaxScaler(clip=True).fit(_engineered_matrix(df, self.eng_names))
        words = [f"word::{t}" for t in self.word_.get_feature_names_out()]
        chars = [f"char::{t}" for t in self.char_.get_feature_names_out()] if self.char_ is not None else []
        self.feature_names_ = np.array(words + chars + [f"eng::{n}" for n in self.eng_names], dtype=object)
        return self

    def transform(self, df: pd.DataFrame) -> sp.csr_matrix:
        blocks = [self.word_.transform(self._texts(df, MAX_TEXT_CHARS_WORD))]
        if self.char_ is not None:
            blocks.append(self.char_.transform(self._texts(df, MAX_TEXT_CHARS_CHAR)))
        if self.eng_names:
            eng = self.scaler_.transform(_engineered_matrix(df, self.eng_names))
            blocks.append(sp.csr_matrix(eng.astype(np.float32)))
        return sp.hstack(blocks, format="csr")

    def fit_transform(self, df: pd.DataFrame) -> sp.csr_matrix:
        return self.fit(df).transform(df)


# ----------------------------------------------------------------------------------------
# indicators, risk score
# ----------------------------------------------------------------------------------------
# Expert-assigned severities r_k in [0,1]; risk R = 1 - prod_k (1 - r_k) over triggered indicators.
RISK_SEVERITY = {
    "ip_url": 0.50, "href_text_mismatch": 0.40, "url_userinfo_at": 0.40, "punycode_url": 0.40,
    "url_shortener": 0.25, "excessive_subdomains": 0.25, "suspicious_tld": 0.20, "nonstandard_port": 0.20,
    "credential_request": 0.35, "credential_plus_link": 0.30, "urgency_language": 0.15,
    "promotional_language": 0.20, "financial_lure": 0.30,
    "reply_to_mismatch": 0.15, "display_name_mismatch": 0.40, "message_id_missing": 0.15, "date_missing": 0.10,
}
# Return-Path and Message-ID domain mismatches are deliberately NOT risk indicators: on the SpamAssassin
# corpus they are far more common in legitimate mailing-list traffic than in spam (62% / 55% of ham).
# They remain available to the classifiers as ordinary features.


def describe_indicators(rec: dict) -> Dict[str, object]:
    """Human-readable evidence + heuristic risk score R in [0,1] for one record."""
    subject, body = rec.get("subject", "") or "", rec.get("body", "") or ""
    matches = lexicon_matches(f"{subject}\n{body}")
    feats = record_features(rec)
    infos = [analyse_url(u) for u in (rec.get("urls") or [])[:200]]

    triggered: List[Tuple[str, str]] = []  # (indicator key, readable evidence)

    def add(key: str, text: str):
        triggered.append((key, text))

    ips = [i["url"] for i in infos if i["is_ip"]]
    if ips:
        add("ip_url", f"IP-address URL: {ips[0][:80]}")
    if feats["href_mismatch_count"] > 0:
        add("href_text_mismatch", f"{int(feats['href_mismatch_count'])} link(s) whose visible text names a different site than the target")
    if any(i["has_at"] for i in infos):
        add("url_userinfo_at", "URL containing '@' (can disguise the real host)")
    if any(i["punycode"] for i in infos):
        add("punycode_url", "Punycode (xn--) domain")
    short = [i["host"] for i in infos if i["shortener"]]
    if short:
        add("url_shortener", f"URL shortener: {short[0]}")
    deep = [i["host"] for i in infos if i["subdomain_depth"] >= 3]
    if deep:
        add("excessive_subdomains", f"Excessive subdomains: {deep[0][:60]}")
    tld = [i["host"] for i in infos if i["susp_tld"]]
    if tld:
        add("suspicious_tld", f"Suspicious TLD: {tld[0][:60]}")
    if any(i["nonstd_port"] for i in infos):
        add("nonstandard_port", "URL with non-standard port")
    if matches["credential"]:
        add("credential_request", "Credential/account-verification language: " + ", ".join(sorted(set(matches["credential"]))[:4]))
        if infos:
            add("credential_plus_link", "Credential language together with a link")
    if matches["urgency"]:
        add("urgency_language", "Urgency language: " + ", ".join(sorted(set(matches["urgency"]))[:4]))
    if len(matches["promotional"]) >= 2:
        add("promotional_language", "Promotional language: " + ", ".join(sorted(set(matches["promotional"]))[:4]))
    if matches["financial_lure"]:
        add("financial_lure", "Financial-lure language: " + ", ".join(sorted(set(matches["financial_lure"]))[:3]))

    header_performed = bool(rec.get("has_headers"))
    if header_performed:
        if feats["hdr_reply_to_mismatch"]:
            add("reply_to_mismatch", "Reply-To domain differs from From domain")
        if feats["hdr_display_name_mismatch"]:
            add("display_name_mismatch", "Display name names a different address/domain than the sender")
        if feats["hdr_msgid_missing"]:
            add("message_id_missing", "Missing Message-ID header")
        if feats["hdr_date_missing"]:
            add("date_missing", "Missing Date header")

    survive = 1.0
    for key, _ in triggered:
        survive *= 1.0 - RISK_SEVERITY[key]
    return {
        "header_analysis_performed": header_performed,
        "lexicon_matches": {k: sorted(set(v)) for k, v in matches.items()},
        "n_urls": len(infos),
        "triggered": triggered,
        "risk_score": float(1.0 - survive),
    }


def risk_scores(df: pd.DataFrame) -> np.ndarray:
    return np.array([describe_indicators(r)["risk_score"] for r in df.to_dict("records")])
