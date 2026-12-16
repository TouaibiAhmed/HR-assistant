"""Remove PII (emails, phones, URLs, addresses, names, age/gender) from CV text.

Removals are logged by type and count only; the removed values themselves are
never written to logs, to respect the privacy requirement.
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL_RE = re.compile(r"(?:https?://|www\.)\S+|\b(?:linkedin|github)\.com/\S*", re.I)
PHONE_RE = re.compile(r"(?<!\w)(?:\+|00)?\d[\d\s().-]{7,}\d(?!\w)")
STREET_RE = re.compile(
    r"\b\d{1,5}\s+(?:[A-Za-zÀ-ÿ'.-]+\s+){0,4}"
    r"(?:street|st|avenue|ave|road|rd|boulevard|blvd|lane|ln|drive|dr|rue|allée|allee|"
    r"chemin|impasse|place|way|court|ct)\b\.?(?:[^\n]{0,30}\b\d{4,5}\b)?",
    re.I,
)
POSTAL_RE = re.compile(r"\b\d{5}(?:-\d{4})?\b(?=\s+[A-ZÀ-Ý][a-zà-ÿ]+)")
LABELLED_RE = re.compile(
    r"^\s*(?:full\s+name|name|nom|prénom|prenom|address|adresse|age|âge|gender|sex|sexe|"
    r"date\s+of\s+birth|dob|birth\s*date|date\s+de\s+naissance|nationality|nationalité|"
    r"marital\s+status)\s*[:\-–].*$",
    re.I | re.M,
)
NAME_LINE_RE = re.compile(r"^(?:[A-ZÀ-Ý][a-zà-ÿ'’-]+|[A-ZÀ-Ý]{2,})(?:\s+(?:[A-ZÀ-Ý][a-zà-ÿ'’-]+|[A-ZÀ-Ý]{2,})){1,2}$")
NAME_STOPWORDS = {
    "summary", "experience", "education", "skills", "profile", "objective", "resume", "curriculum",
    "vitae", "manager", "engineer", "developer", "designer", "analyst", "specialist", "assistant",
    "director", "consultant", "administrator", "officer", "executive", "accountant", "sales",
    "finance", "human", "resources", "hr", "information", "technology", "senior", "junior",
    "representative", "coordinator", "advisor", "intern", "projects", "languages", "certifications",
}


@dataclass
class AnonymizationResult:
    """Anonymized text together with a count of removals per PII type."""

    text: str
    removed: Counter = field(default_factory=Counter)


def _sub(pattern: re.Pattern, token: str, text: str, kind: str, removed: Counter) -> str:
    """Replace all matches of pattern with token and record the count."""
    text, n = pattern.subn(token, text)
    if n:
        removed[kind] += n
    return text


def _looks_like_name(line: str) -> bool:
    """Heuristic: a short capitalised line with no job/heading keywords."""
    line = line.strip()
    if not NAME_LINE_RE.match(line):
        return False
    return not any(w.lower().strip(".,") in NAME_STOPWORDS for w in line.split())


def remove_header_names(text: str, head_lines: int = 5) -> tuple[str, int]:
    """Drop name-like lines found in the first non-empty lines of the CV."""
    lines, seen, count, out = text.split("\n"), 0, 0, []
    for line in lines:
        if line.strip() and seen < head_lines:
            seen += 1
            if _looks_like_name(line):
                count += 1
                continue
        out.append(line)
    return "\n".join(out), count


def anonymize(text: str) -> AnonymizationResult:
    """Remove PII from text and log what kinds of items were removed."""
    removed: Counter = Counter()
    text = _sub(LABELLED_RE, "", text, "labelled_personal_field", removed)
    text = _sub(EMAIL_RE, "[EMAIL]", text, "email", removed)
    text = _sub(URL_RE, "[URL]", text, "url", removed)
    text = _sub(PHONE_RE, "[PHONE]", text, "phone", removed)
    text = _sub(STREET_RE, "[ADDRESS]", text, "address", removed)
    text = _sub(POSTAL_RE, "[ADDRESS]", text, "address", removed)
    text, n_names = remove_header_names(text)
    if n_names:
        removed["name"] += n_names
    logger.info("Anonymization removed: %s", dict(removed) or "nothing")
    return AnonymizationResult(text=text, removed=removed)
