"""Hand-written phrase lexicons used for text-risk features and explanations.

These are *expert heuristics*, not learned from the data. They are used as
(1) engineered count features that the classifiers may or may not rely on,
(2) human-readable evidence in explanations, and
(3) one input to the optional risk guard.
Pattern lists are intentionally short and transparent so they can be audited.
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

_RAW: Dict[str, List[str]] = {
    "urgency": [
        r"urgent(?:ly)?", r"immediate(?:ly)?", r"act now", r"right away", r"asap",
        r"expires?(?: today| soon| in)?", r"expir(?:ed|ing)", r"limited[- ]time", r"last chance",
        r"final notice", r"within (?:24|48|72) hours", r"don'?t delay", r"hurry",
        r"time[- ]sensitive", r"respond (?:now|immediately)", r"today only", r"call now",
    ],
    "promotional": [
        r"free", r"winner", r"you (?:have )?won", r"prize", r"discount", r"\d+% off",
        r"special offer", r"save up to", r"cheap(?:est)?", r"bonus", r"no obligation",
        r"risk[- ]free", r"guarantee(?:d)?", r"order now", r"buy now", r"click here",
        r"viagra", r"casino", r"lottery", r"make money", r"earn \$?\d+", r"work from home",
        r"weight loss", r"mortgage", r"refinanc\w*", r"100% ", r"congratulations",
        r"amazing deal", r"best price", r"unlimited",
    ],
    "credential": [
        r"verify your (?:account|identity|email|information|details)",
        r"confirm your (?:account|identity|password|email|details|information)",
        r"update your (?:account|billing|payment|password|information|details)",
        r"your account (?:has been|will be|is) (?:suspended|locked|limited|closed|compromised|disabled)",
        r"log ?in (?:to|now|here)", r"sign ?in (?:to|now|here)", r"password", r"user ?name",
        r"security (?:alert|notice|update|check)", r"unusual (?:activity|sign-?in|login)",
        r"social security", r"\bssn\b", r"bank account", r"credit card (?:number|details|information)",
        r"\bpin\b (?:number|code)", r"account number", r"re-?activate", r"validate your",
    ],
    "financial_lure": [
        r"wire transfer", r"inheritance", r"next of kin", r"beneficiary", r"western union",
        r"million (?:dollars|usd|pounds)", r"transfer (?:of )?funds", r"business proposal",
        r"investment opportunity", r"payment (?:pending|required|overdue)",
    ],
}

LEXICONS: Dict[str, List[re.Pattern]] = {
    cat: [re.compile(r"(?<![a-z0-9])" + p + r"(?![a-z0-9])", re.IGNORECASE) for p in pats]
    for cat, pats in _RAW.items()
}


def lexicon_matches(text: str) -> Dict[str, List[str]]:
    """Return {category: [matched phrase, ...]} (case preserved, de-duplicated)."""
    out: Dict[str, List[str]] = {}
    text = text or ""
    for cat, patterns in LEXICONS.items():
        found: List[str] = []
        for pat in patterns:
            for m in pat.finditer(text):
                phrase = m.group(0).strip().lower()
                found.append(phrase)
        out[cat] = found
    return out


def lexicon_counts(text: str) -> Dict[str, int]:
    return {cat: len(v) for cat, v in lexicon_matches(text).items()}


def total_hits(text: str) -> int:
    return sum(lexicon_counts(text).values())
