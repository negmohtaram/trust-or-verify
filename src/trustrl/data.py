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
