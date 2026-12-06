"""Deterministic local PII scrubber applied before NLP extraction or persistence."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"']+", re.IGNORECASE)
HANDLE_RE = re.compile(r"(?<![A-Za-z0-9._%+\-])@[A-Za-z0-9_]{2,32}\b")
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}(?!\w)"
)
ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+(?:[A-Z][A-Za-z0-9.\-]+\s+){1,3}"
    r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Place|Pl)\.?\b",
    re.IGNORECASE,
)

# Cue-based named entity redaction without distorting sentence-initial pronouns
PERSON_CUE_RE = re.compile(
    r"\b(?:with|saw|met|texted|called|told|asked|dated|seeing|named)\s+([A-Z][a-z]{2,20})\b"
)
ORG_CUE_RE = re.compile(
    r"\b(?:works?\s+at|worked\s+at|job\s+at|interns?\s+at|company\s+called)\s+"
    r"([A-Z][A-Za-z0-9&.\-]*(?:\s+[A-Z][A-Za-z0-9&.\-]*){0,2})"
)
LOC_CUE_RE = re.compile(
    r"\b(?:lives?\s+in|moved\s+to|visiting\s+from|neighborhood\s+in)\s+"
    r"([A-Z][A-Za-z.\-]*(?:\s+[A-Z][A-Za-z.\-]*){0,1})"
)

NON_PERSON_WORDS = frozenset(
    {
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
        "Hinge",
        "Bumble",
        "Tinder",
        "Coffee",
        "Dinner",
        "Brunch",
        "Drinks",
        "Date",
        "Today",
        "Tonight",
        "Yesterday",
        "Someone",
        "Everyone",
        "Nothing",
    }
)


@dataclass
class ScrubResult:
    scrubbed_text: str
    redaction_count: int = 0
    redaction_types: list[str] = field(default_factory=list)


def scrub_pii(text: str, person_aliases: Iterable[str] | None = None) -> ScrubResult:
    """Redact direct PII and person aliases locally while preserving behavioral meaning."""
    if not text:
        return ScrubResult(scrubbed_text="", redaction_count=0, redaction_types=[])

    scrubbed = text
    total_count = 0
    found_types: list[str] = []

    def _record(label: str, count: int) -> None:
        nonlocal total_count
        if count > 0:
            total_count += count
            if label not in found_types:
                found_types.append(label)

    # 1. Explicit email, URL, handle, phone, street address
    scrubbed, n = EMAIL_RE.subn("[EMAIL]", scrubbed)
    _record("EMAIL", n)

    scrubbed, n = URL_RE.subn("[URL]", scrubbed)
    _record("URL", n)

    scrubbed, n = HANDLE_RE.subn("[HANDLE]", scrubbed)
    _record("HANDLE", n)

    scrubbed, n = PHONE_RE.subn("[PHONE]", scrubbed)
    _record("PHONE", n)

    scrubbed, n = ADDRESS_RE.subn("[ADDRESS]", scrubbed)
    _record("ADDRESS", n)

    # 2. Explicit person nicknames/aliases (sorted longest-first)
    if person_aliases:
        cleaned_aliases = sorted(
            {a.strip() for a in person_aliases if a and len(a.strip()) >= 2},
            key=len,
            reverse=True,
        )
        for alias in cleaned_aliases:
            # Skip generic descriptive nicknames unless matched directly
            for token in [alias, *(alias.split() if len(alias.split()) > 1 else [])]:
                if len(token) < 3 or token.lower() in {"the", "and", "guy", "girl", "from"}:
                    continue
                alias_re = re.compile(rf"\b{re.escape(token)}\b", re.IGNORECASE)
                scrubbed, n = alias_re.subn("[PERSON]", scrubbed)
                _record("PERSON", n)

    # 3. Cue-based person, org, location scrubbing
    def _replace_person_cue(match: re.Match[str]) -> str:
        candidate = match.group(1)
        if candidate in NON_PERSON_WORDS:
            return match.group(0)
        _record("PERSON", 1)
        prefix = match.group(0)[: match.start(1) - match.start(0)]
        return f"{prefix}[PERSON]"

    scrubbed = PERSON_CUE_RE.sub(_replace_person_cue, scrubbed)

    def _replace_org_cue(match: re.Match[str]) -> str:
        _record("ORG", 1)
        prefix = match.group(0)[: match.start(1) - match.start(0)]
        return f"{prefix}[ORG]"

    scrubbed = ORG_CUE_RE.sub(_replace_org_cue, scrubbed)

    def _replace_loc_cue(match: re.Match[str]) -> str:
        _record("LOCATION", 1)
        prefix = match.group(0)[: match.start(1) - match.start(0)]
        return f"{prefix}[LOCATION]"

    scrubbed = LOC_CUE_RE.sub(_replace_loc_cue, scrubbed)

    return ScrubResult(
        scrubbed_text=scrubbed,
        redaction_count=total_count,
        redaction_types=found_types,
    )
