"""Cleaning and sampling of NYC 311 records before any fault is injected.

All functions here are pure: no network, no files. Fetching lives elsewhere.
"""

import hashlib
import re

AGENCIES = ("NYPD", "HPD", "DSNY", "DOT", "DEP", "DOB", "DPR", "DOHMH")

# Names and abbreviations an agency can appear under in resolution text.
AGENCY_ALIASES = {
    "NYPD": ("nypd", "police department", "new york city police"),
    "HPD": ("hpd", "housing preservation and development"),
    "DSNY": ("dsny", "department of sanitation", "sanitation"),
    "DOT": ("dot", "department of transportation"),
    "DEP": ("dep", "environmental protection"),
    "DOB": ("dob", "department of buildings"),
    "DPR": ("dpr", "parks and recreation", "parks department"),
    "DOHMH": ("dohmh", "health and mental hygiene", "department of health"),
}

QUESTION_TYPES = ("agency", "status", "closed_date", "problem")

_MOJIBAKE_MARKERS = ("â", "Ã")
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PHONE = re.compile(r"\(?\b\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")
_ADDRESS = re.compile(
    r"\b\d{1,5}\s+(?:[a-z0-9]+\s+){0,3}"
    r"(?:street|st|avenue|ave|road|rd|boulevard|blvd|place|pl|drive|dr|lane|ln)\b",
    re.IGNORECASE,
)

_DATE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b")
_TIME = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm)?\b", re.IGNORECASE)
_NUMBER = re.compile(r"\d+")

# Text that says nothing about the state of this ticket.
_NO_STATE = (
    re.compile(r"available on the .{0,60}website", re.IGNORECASE),
    re.compile(r"duplicate of", re.IGNORECASE),
)
_MIN_WORDS = 8


def fix_text(text: str) -> str:
    """Repair UTF-8 text that was decoded as Latin-1 or CP1252, then tidy spacing."""
    if any(m in text for m in _MOJIBAKE_MARKERS):
        for encoding in ("latin-1", "cp1252"):
            try:
                text = text.encode(encoding).decode("utf-8")
                break
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
    return " ".join(text.translate(_QUOTES).split())


def has_personal_data(text: str) -> bool:
    """True if the text contains an email address, phone number or street address."""
    return bool(_EMAIL.search(text) or _PHONE.search(text) or _ADDRESS.search(text))


def template_id(text: str) -> str:
    """Stable id shared by texts that differ only in dates, times or numbers."""
    norm = fix_text(text).lower()
    norm = _DATE.sub("<date>", norm)
    norm = _TIME.sub("<time>", norm)
    norm = _NUMBER.sub("<num>", norm)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def mentions_agency(text: str) -> bool:
    low = fix_text(text).lower()
    return any(
        re.search(rf"\b{re.escape(alias)}\b", low)
        for aliases in AGENCY_ALIASES.values()
        for alias in aliases
    )


def evidence_level(text: str, question_type: str) -> str:
    """'informative' if the text can support or contradict the answer, else 'none'.

    The same text can be informative for one question and empty for another:
    a referral to an agency website names the agency but says nothing about status.
    """
    if question_type not in QUESTION_TYPES:
        raise ValueError(f"unknown question type: {question_type}")
    clean = fix_text(text)
    if question_type == "agency":
        return "informative" if mentions_agency(clean) else "none"
    if len(clean.split()) < _MIN_WORDS or any(p.search(clean) for p in _NO_STATE):
        return "none"
    return "informative"


def _order_key(seed: int, unique_key: str) -> str:
    return hashlib.sha256(f"{seed}:{unique_key}".encode()).hexdigest()


def sample_records(
    rows: list[dict],
    seed: int,
    agencies: tuple[str, ...] = AGENCIES,
    per_agency: int = 600,
    max_per_template: int = 30,
    max_open_share: float = 0.2,
) -> list[dict]:
    """Stratified, capped and deterministic sample of cleaned records.

    Each agency gets up to `per_agency` records. Records that are not closed fill up
    to `max_open_share` of each agency's quota first, so an open status also appears
    in clean records. No template appears more than `max_per_template` times.
    The result does not depend on the order of `rows`.
    """
    candidates = []
    for row in rows:
        text = fix_text(row.get("resolution_description") or "")
        if row.get("agency") not in agencies or not text or has_personal_data(text):
            continue
        candidates.append({**row, "resolution_description": text, "template_id": template_id(text)})
    candidates.sort(key=lambda r: _order_key(seed, str(r["unique_key"])))

    template_counts: dict[str, int] = {}
    chosen = []
    open_quota = int(per_agency * max_open_share)
    for agency in agencies:
        pool = [r for r in candidates if r["agency"] == agency]
        not_closed = [r for r in pool if r.get("status") != "Closed"]
        closed = [r for r in pool if r.get("status") == "Closed"]
        taken: list[dict] = []
        for group, limit in ((not_closed, open_quota), (closed, per_agency)):
            n_from_group = 0
            for r in group:
                if len(taken) >= per_agency or n_from_group >= limit:
                    break
                tid = r["template_id"]
                if template_counts.get(tid, 0) >= max_per_template:
                    continue
                template_counts[tid] = template_counts.get(tid, 0) + 1
                taken.append(r)
                n_from_group += 1
        chosen.extend(taken)
    return chosen
