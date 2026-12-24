"""Load the frozen snapshot and build every split (shared by the CLIs)."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from trustrl.faults import Episode, build_all

SAMPLE = Path("data/raw/sample.jsonl")
SPLITS = Path("data/splits.json")
SUMMARY = Path("data/episodes_summary.json")


@lru_cache(maxsize=2)
def load_built(sample: Path = SAMPLE, splits_path: Path = SPLITS) -> dict[str, list[Episode]]:
    records = [json.loads(x) for x in Path(sample).read_text().splitlines() if x]
    splits = json.loads(Path(splits_path).read_text())
    return build_all(records, splits, splits["seed"])


def data_seed(splits_path: Path = SPLITS) -> int:
    return json.loads(Path(splits_path).read_text())["seed"]


def data_fingerprint() -> dict:
    """Checksums recorded with every run, so a result can be tied to the exact data."""
    out = {}
    for p in (SAMPLE, SPLITS, SUMMARY):
        if Path(p).exists():
            out[str(p)] = hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]
    return out


CONFIRM_SPLIT = "confirm_test"
CONFIRM_TICKETS = 600


@lru_cache(maxsize=2)
def load_confirm(
    sample: Path = SAMPLE, splits_path: Path = SPLITS, n: int = CONFIRM_TICKETS
) -> list[Episode]:
    """A second held-out test on fresh tickets, built after the first test was read.

    Tickets come from the reserve (never in any split), seen templates only, taken in the
    split seed's order and balanced across agencies. Episodes are made by the held-out
    builder (clean + schema drift or near-miss, nested layout), then renamed."""
    from dataclasses import replace

    from trustrl.faults import build_heldout, related_agencies
    from trustrl.snapshot import _order_key, _take_balanced

    records = [json.loads(x) for x in Path(sample).read_text().splitlines() if x]
    splits = json.loads(Path(splits_path).read_text())
    seed = splits["seed"]
    by_key = {r["unique_key"]: r for r in records}
    unseen = set(splits["unseen_templates"])
    pool = [by_key[k] for k in splits["reserve"] if by_key[k]["template_id"] not in unseen]
    pool = sorted(pool, key=lambda r: _order_key(seed + 1, str(r["unique_key"])))
    picked, _ = _take_balanced(pool, n)
    episodes = build_heldout(picked, seed + 1, related_agencies(records))
    return [
        replace(
            e,
            split=CONFIRM_SPLIT,
            episode_id=e.episode_id.replace("heldout_test-", f"{CONFIRM_SPLIT}-", 1),
        )
        for e in episodes
    ]
