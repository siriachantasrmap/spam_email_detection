"""Robust parsing of raw RFC-822 emails and plain (subject, body) input.

Every loader and the Streamlit app go through the same record schema so that
training-time and inference-time features are computed identically.

Header-derived fields are only populated when the source really contains
headers (``has_headers=True``). Sources that only provide subject + body
(for example the Enron-Spam pre-processed release) get ``has_headers=False``
and downstream code must not claim that header analysis was performed.
"""
from __future__ import annotations

import re
from email import policy
from email.parser import BytesParser
from email.utils import parseaddr
from html.parser import HTMLParser
from typing import Dict, List, Optional
from urllib.parse import urlparse

from .config import MAX_BODY_CHARS_STORED

URL_RE = re.compile(r"""(?i)\b((?:https?://|ftp://|www\.)[^\s<>"'\[\]{}|\\^`]+)""")
_TRAIL_PUNCT = ".,;:!?)>]}'\""

RECORD_DEFAULTS = {
    "subject": "",
    "body": "",
    "urls": [],
    "n_anchors": 0,
    "n_href_mismatch": 0,
    "has_html": False,
    "html_only": False,
    "from_header": "",
    "reply_to_header": "",
    "return_path_header": "",
    "to_header": "",
    "message_id": "",
    "date_header": "",
    "n_received": 0,
    "x_mailer": False,
    "has_headers": False,
}


class _HTMLExtractor(HTMLParser):
    """Collects visible text, hrefs and (href, anchor text) pairs."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.text: List[str] = []
        self.hrefs: List[str] = []
        self.anchors: List[tuple] = []
        self._skip = 0
        self._cur_href: Optional[str] = None
        self._cur_anchor: List[str] = []

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in ("script", "style", "head"):
            self._skip += 1
        elif tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.hrefs.append(href.strip())
                self._cur_href = href.strip()
                self._cur_anchor = []
        elif tag in ("br", "p", "div", "tr", "li"):
            self.text.append("\n")

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in ("script", "style", "head") and self._skip:
            self._skip -= 1
        elif tag == "a" and self._cur_href is not None:
            self.anchors.append((self._cur_href, " ".join(self._cur_anchor).strip()))
            self._cur_href = None
            self._cur_anchor = []

    def handle_data(self, data):
        if self._skip:
            return
        self.text.append(data)
        if self._cur_href is not None:
            self._cur_anchor.append(data.strip())


def _safe_header(msg, name: str) -> str:
    try:
        value = msg.get(name)
        return "" if value is None else str(value).strip()
    except Exception:
        try:
            for key, val in msg.raw_items():
                if key.lower() == name.lower():
                    return str(val).strip()
        except Exception:
            pass
        return ""


def _decode_part(part) -> str:
    try:
        content = part.get_content()
        if isinstance(content, str):
            return content
        if isinstance(content, (bytes, bytearray)):
            return bytes(content).decode("utf-8", errors="replace")
    except Exception:
        pass
    try:
        payload = part.get_payload(decode=True)
        if payload is None:
            return ""
        charset = part.get_content_charset() or "utf-8"
        try:
            return payload.decode(charset, errors="replace")
        except LookupError:
            return payload.decode("utf-8", errors="replace")
    except Exception:
        return ""


def clean_url(url: str) -> str:
    return url.rstrip(_TRAIL_PUNCT)


def extract_urls(text: str) -> List[str]:
    return [clean_url(u) for u in URL_RE.findall(text or "")]


def _host_of(url_or_text: str) -> str:
    candidate = url_or_text.strip()
    if not re.match(r"(?i)^[a-z][a-z0-9+.-]*://", candidate):
        candidate = "http://" + candidate
    try:
        return (urlparse(candidate).hostname or "").lower()
    except ValueError:
        return ""


def _registrable(host: str) -> str:
    parts = [p for p in host.split(".") if p]
    if len(parts) <= 2:
        return ".".join(parts)
    if parts[-2] in {"co", "com", "org", "net", "gov", "ac", "edu"} and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _count_href_mismatch(anchors) -> int:
    """Anchors whose visible text looks like a URL/domain different from the href target."""
    n = 0
    for href, text in anchors:
        if not text or not re.search(r"(?i)(https?://|www\.|\b[a-z0-9-]+\.(com|net|org|info|biz|ru|cn)\b)", text):
            continue
        shown = URL_RE.findall(text)
        shown_host = _host_of(shown[0]) if shown else _host_of(text.split()[0])
        real_host = _host_of(href)
        if shown_host and real_host and _registrable(shown_host) != _registrable(real_host):
            n += 1
    return n


def parse_email_bytes(raw: bytes) -> Dict:
    """Parse raw RFC-822 bytes into the AURORA record schema.

    Raises ValueError for content that cannot be parsed at all.
    """
    if raw is None or not raw.strip():
        raise ValueError("empty message")
    msg = BytesParser(policy=policy.default).parsebytes(raw)

    plain_parts: List[str] = []
    html_parts: List[str] = []
    for part in msg.walk():
        if part.is_multipart():
            continue
        if part.get_content_maintype() != "text":
            continue
        try:
            if part.get_content_disposition() == "attachment":
                continue
        except Exception:
            pass
        subtype = part.get_content_subtype()
        text = _decode_part(part)
        if not text:
            continue
        if subtype == "plain":
            plain_parts.append(text)
        elif subtype == "html":
            html_parts.append(text)

    html_text, hrefs, anchors = "", [], []
    if html_parts:
        extractor = _HTMLExtractor()
        for html in html_parts:
            try:
                extractor.feed(html)
            except Exception:
                continue
        html_text = re.sub(r"[ \t]+", " ", "".join(extractor.text))
        html_text = re.sub(r"\n\s*\n+", "\n\n", html_text).strip()
        hrefs, anchors = extractor.hrefs, extractor.anchors

    body_plain = "\n".join(plain_parts).strip()
    html_only = not body_plain and bool(html_text)
    body = body_plain if body_plain else html_text

    urls = extract_urls(body_plain) + [clean_url(h) for h in hrefs if re.match(r"(?i)^(https?|ftp)://|^www\.", h)]
    if html_parts:
        urls += extract_urls("\n".join(html_parts))
    seen, ordered = set(), []
    for u in urls:
        if u not in seen:
            seen.add(u)
            ordered.append(u)

    record = dict(RECORD_DEFAULTS)
    record.update(
        subject=_safe_header(msg, "subject"),
        body=body[:MAX_BODY_CHARS_STORED],
        urls=ordered[:200],
        n_anchors=len(anchors),
        n_href_mismatch=_count_href_mismatch(anchors),
        has_html=bool(html_parts),
        html_only=html_only,
        from_header=_safe_header(msg, "from"),
        reply_to_header=_safe_header(msg, "reply-to"),
        return_path_header=_safe_header(msg, "return-path"),
        to_header=_safe_header(msg, "to"),
        message_id=_safe_header(msg, "message-id"),
        date_header=_safe_header(msg, "date"),
        n_received=len(msg.get_all("received", []) or []),
        x_mailer=bool(_safe_header(msg, "x-mailer") or _safe_header(msg, "user-agent")),
    )
    # Headers are "available" only if the source really carried envelope-style
    # headers. A bare "Subject:" line (Enron-Spam) does not count.
    record["has_headers"] = bool(record["from_header"] or record["n_received"] > 0)
    return record


def record_from_text(subject: str = "", body: str = "") -> Dict:
    """Build a record from user-typed subject/body (no headers available)."""
    record = dict(RECORD_DEFAULTS)
    record.update(
        subject=(subject or "").strip(),
        body=(body or "").strip()[:MAX_BODY_CHARS_STORED],
        urls=list(dict.fromkeys(extract_urls(f"{subject}\n{body}"))),
        has_headers=False,
    )
    return record


def split_addr(header_value: str):
    """Return (display_name, address_lower, domain_lower) for an address header."""
    name, addr = parseaddr(header_value or "")
    addr = (addr or "").strip().lower()
    domain = addr.rsplit("@", 1)[1] if "@" in addr else ""
    return name or "", addr, domain
