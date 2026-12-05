"""Fetch a frozen sample of NYC 311 service requests from NYC Open Data.

One seeded day per month of a year, all records with a resolution text for the
chosen agencies, only the fields the task needs (no addresses or locations).
The raw file is hashed and described in a manifest so the snapshot can be checked.

    python -m trustrl.fetch --seed 20261205
"""

import argparse
import calendar
import hashlib
import json
import random
import ssl
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

import certifi

from trustrl.snapshot import AGENCIES

DATASET = "erm2-nwe9"
DATA_URL = f"https://data.cityofnewyork.us/resource/{DATASET}.json"
META_URL = f"https://data.cityofnewyork.us/api/views/{DATASET}.json"
FIELDS = (
    "unique_key",
    "created_date",
    "closed_date",
    "agency",
    "complaint_type",
    "descriptor",
    "status",
    "resolution_description",
)
ROW_LIMIT = 50_000


def pick_days(seed: int, year: int = 2024) -> list[date]:
    """One random day per month, the same for the same seed."""
    rng = random.Random(seed)
    return [date(year, m, rng.randint(1, calendar.monthrange(year, m)[1])) for m in range(1, 13)]


def build_query(day: date, agencies: tuple[str, ...] = AGENCIES) -> dict[str, str]:
    """SoQL parameters for all records of one day that have a resolution text."""
    names = ", ".join(f"'{a}'" for a in agencies)
    where = (
        f"created_date between '{day.isoformat()}T00:00:00' and '{day.isoformat()}T23:59:59' "
        f"AND resolution_description IS NOT NULL AND agency in ({names})"
    )
    return {
        "$select": ",".join(FIELDS),
        "$where": where,
        "$order": "unique_key",
        "$limit": str(ROW_LIMIT),
    }


def check_schema(meta: dict) -> None:
    """Fail early if the dataset no longer has a field this project reads."""
    names = {c["fieldName"] for c in meta.get("columns", [])}
    missing = [f for f in FIELDS if f not in names]
    if missing:
        raise RuntimeError(f"dataset {DATASET} is missing fields: {missing}")


def get_json(url: str, params: dict[str, str] | None = None) -> object:
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, timeout=180, context=context) as resp:
        return json.load(resp)


def fetch(days: list[date], raw_path: Path, manifest_path: Path, get=get_json) -> dict:
    """Download the given days, write the raw rows and a manifest, return the manifest."""
    check_schema(get(META_URL))
    rows, per_day = [], {}
    for day in days:
        batch = get(DATA_URL, build_query(day))
        if len(batch) >= ROW_LIMIT:
            raise RuntimeError(f"{day} hit the row limit; the day would be truncated")
        per_day[day.isoformat()] = len(batch)
        rows.extend(batch)
    rows.sort(key=lambda r: r["unique_key"])

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode("utf-8")
    raw_path.write_bytes(body)
    manifest = {
        "dataset": DATASET,
        "source": DATA_URL,
        "fields": list(FIELDS),
        "agencies": list(AGENCIES),
        "days": [d.isoformat() for d in days],
        "rows_per_day": per_day,
        "rows": len(rows),
        "raw_file": raw_path.name,
        "sha256": hashlib.sha256(body).hexdigest(),
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/nyc311.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    args = parser.parse_args()
    manifest = fetch(pick_days(args.seed, args.year), args.raw, args.manifest)
    n_rows, n_days, digest = manifest["rows"], len(manifest["days"]), manifest["sha256"][:12]
    print(f"{n_rows} rows from {n_days} days, sha256 {digest}")


if __name__ == "__main__":
    main()
