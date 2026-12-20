"""Cleaning, sampling and splitting of NYC 311 records before any fault is injected.

The functions are pure (no network, no files). `main` reads the raw file written by
`trustrl.fetch` and writes the split file:

    python -m trustrl.snapshot
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

AGENCIES = ("NYPD", "HPD", "DSNY", "DOT", "DEP", "DOB", "DPR", "DOHMH")

# Names and abbreviations an agency can appear under in resolution text.
AGENCY_ALIASES = {
    "NYPD": ("nypd", "police department", "new york city police"),
    "HPD": ("hpd", "housing preservation and development"),
    "DSNY": ("dsny", "department of sanitation", "sanitation"),
    "DOT": ("dot", "department of transportation"),
    "DEP": ("dep", "environmental protection"),
    "DOB": ("dob", "department of buildings"),
    "DPR": ("dpr", "nyc parks", "parks and recreation", "parks department"),
    "DOHMH": ("dohmh", "health and mental hygiene", "department of health", "health department"),
}

# Full names, used when a tool response or a candidate answer names an agency.
AGENCY_NAMES = {
    "NYPD": "New York City Police Department",
    "HPD": "Department of Housing Preservation and Development",
    "DSNY": "Department of Sanitation",
    "DOT": "Department of Transportation",
    "DEP": "Department of Environmental Protection",
    "DOB": "Department of Buildings",
    "DPR": "Department of Parks and Recreation",
    "DOHMH": "Department of Health and Mental Hygiene",
}

QUESTION_TYPES = ("agency", "status", "closed_date", "problem")

_MOJIBAKE_MARKERS = ("\u00e2", "\u00c2", "\u00c3")  # â Â Ã
_STRAY_NBSP = re.compile("\u00c2(?=\\s|$)")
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
_PLACEHOLDERS = {"n/a", "na", "none", "null", "-", "."}


def fix_text(text: str) -> str:
    """Repair UTF-8 text that was decoded as Latin-1 or CP1252, then tidy spacing."""
    if any(m in text for m in _MOJIBAKE_MARKERS):
        for encoding in ("latin-1", "cp1252"):
            try:
                text = text.encode(encoding).decode("utf-8")
                break
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
        # A lone broken non-breaking space (its second byte was trimmed away).
        text = _STRAY_NBSP.sub(" ", text)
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
        if row.get("agency") not in agencies or has_personal_data(text):
            continue
        if not text or text.lower() in _PLACEHOLDERS:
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


SPLIT_SIZES = {"train": 800, "val": 150, "iid_test": 400, "heldout_test": 300}


def _take_balanced(pool: list[dict], n: int) -> tuple[list[dict], list[dict]]:
    """Take up to n records, one agency at a time in turn, keeping the pool's order."""
    queues: dict[str, list[dict]] = {}
    for r in pool:
        queues.setdefault(r["agency"], []).append(r)
    taken: list[dict] = []
    while len(taken) < n and any(queues.values()):
        for agency in sorted(queues):
            if queues[agency] and len(taken) < n:
                taken.append(queues[agency].pop(0))
    taken_keys = {r["unique_key"] for r in taken}
    return taken, [r for r in pool if r["unique_key"] not in taken_keys]


def split_tickets(
    records: list[dict],
    seed: int,
    sizes: dict[str, int] = SPLIT_SIZES,
    unseen_template_share: float = 0.15,
    unseen_tickets: int = 100,
) -> dict:
    """Split sampled records by ticket, before any variant is generated.

    About `unseen_template_share` of the template ids (at least one per agency, never
    an agency's last one) are kept out of train, validation and the held-out test.
    Up to `unseen_tickets` of their records join the IID test, so the IID test has a
    seen-template part and an unseen-template part. Records not used go to `reserve`.
    """
    recs = sorted(records, key=lambda r: _order_key(seed, str(r["unique_key"])))
    agencies = sorted({r["agency"] for r in recs})
    by_agency = {
        a: sorted(
            {r["template_id"] for r in recs if r["agency"] == a}, key=lambda t: _order_key(seed, t)
        )
        for a in agencies
    }
    n_templates = len({r["template_id"] for r in recs})
    n_unseen = max(len(agencies), round(unseen_template_share * n_templates))
    unseen: set[str] = set()
    depth = 0
    while len(unseen) < n_unseen:
        added = False
        for a in agencies:
            if depth < len(by_agency[a]) - 1 and len(unseen) < n_unseen:
                unseen.add(by_agency[a][depth])
                added = True
        if not added:
            break
        depth += 1

    unseen_pool = [r for r in recs if r["template_id"] in unseen]
    rest = [r for r in recs if r["template_id"] not in unseen]
    iid_unseen, unseen_left = _take_balanced(unseen_pool, unseen_tickets)

    splits: dict[str, list[dict]] = {}
    for name in ("train", "val", "heldout_test"):
        splits[name], rest = _take_balanced(rest, sizes[name])
    iid_seen, rest = _take_balanced(rest, sizes["iid_test"] - len(iid_unseen))
    splits["iid_test"] = iid_unseen + iid_seen

    for name, size in sizes.items():
        if len(splits[name]) < size:
            raise ValueError(f"not enough records for {name}: {len(splits[name])} < {size}")

    def keys(rs):
        return [r["unique_key"] for r in rs]

    return {
        "seed": seed,
        "splits": {name: keys(splits[name]) for name in sizes},
        "iid_unseen_template": keys(iid_unseen),
        "unseen_templates": sorted(unseen),
        "reserve": keys(rest + unseen_left),
    }


def summarize(records: list[dict], split: dict) -> dict:
    """Counts that show whether the sample and split did what the design asks."""
    by_key = {r["unique_key"]: r for r in records}
    out = {
        "records": len(records),
        "templates": len({r["template_id"] for r in records}),
        "open_share": round(sum(r.get("status") != "Closed" for r in records) / len(records), 3),
        "per_agency": dict(Counter(r["agency"] for r in records)),
        "unseen_templates": len(split["unseen_templates"]),
        "iid_unseen_template_tickets": len(split["iid_unseen_template"]),
    }
    for name, ks in split["splits"].items():
        out[f"{name}_per_agency"] = dict(Counter(by_key[k]["agency"] for k in ks))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample and split the raw 311 snapshot.")
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/nyc311.jsonl"))
    parser.add_argument("--sample", type=Path, default=Path("data/raw/sample.jsonl"))
    parser.add_argument("--splits", type=Path, default=Path("data/splits.json"))
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.raw.read_text().splitlines() if line]
    records = sample_records(rows, seed=args.seed)
    split = split_tickets(records, seed=args.seed)
    args.sample.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
    args.splits.parent.mkdir(parents=True, exist_ok=True)
    args.splits.write_text(json.dumps(split, indent=1) + "\n")
    print(json.dumps(summarize(records, split), indent=1))


if __name__ == "__main__":
    main()
