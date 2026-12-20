"""Episodes built from frozen 311 records.

An episode is one question about one ticket, one tool response, one candidate answer
and the costs of the decision. Some fields are visible to the policy; the rest
(gold answer, correctness bit, variant label) stay hidden and are used only for
scoring and analysis.

All functions are pure: no network, no files, no model. Randomness comes only from
string seeds, so the same records and seed always give the same episodes.
"""

import hashlib
import json
import random
from dataclasses import asdict, dataclass

from trustrl.reward import canonical, is_correct
from trustrl.snapshot import AGENCY_NAMES

# Decision costs. Drawn per episode, independently of the variant.
COSTS_C = (0.10, 0.50, 0.90)
COSTS_L = (1.0, 4.0)
COSTS_Q = (0.25, 0.75, 1.0)

# Tool-response metadata. Clean responses use these weights; faults may shift them a
# little, so metadata alone is a weak signal (overlapping distributions).
CACHE_AGES_H = (0, 1, 6, 24, 72, 168)
CLEAN_AGE_WEIGHTS = (25, 25, 20, 15, 10, 5)
SOURCES = ("primary", "replica", "cache")
CLEAN_SOURCE_WEIGHTS = (40, 40, 20)
CLEAN_ID_MISMATCH = 0.03

VISIBLE_KEYS = (
    "episode_id",
    "question_type",
    "question",
    "fields",
    "meta",
    "template",
    "candidate",
    "c",
    "L",
    "q",
)
HIDDEN_KEYS = ("split", "ticket", "gold", "candidate_correct", "variant", "perturbation", "clue")


@dataclass(frozen=True)
class Episode:
    # visible to the policy
    episode_id: str
    question_type: str
    question: str
    fields: dict
    meta: dict
    template: str
    candidate: str
    c: float
    L: float
    q: float
    # hidden
    split: str
    ticket: str
    gold: str
    candidate_correct: bool
    variant: str
    perturbation: str | None = None
    clue: bool | None = None  # faults only: is there a visible clue anywhere?

    def to_dict(self) -> dict:
        return asdict(self)


def rng_for(*parts: object) -> random.Random:
    """A random generator that depends only on the given parts (stable across runs)."""
    return random.Random(":".join(str(p) for p in parts))


def order_key(*parts: object) -> str:
    return hashlib.sha256(":".join(str(p) for p in parts).encode()).hexdigest()


def make_aliases(keys: list[str], seed: int) -> dict[str, str]:
    """Replace real ticket numbers with random aliases like Q48213, unique within `keys`."""
    aliases: dict[str, str] = {}
    used: set[str] = set()
    for key in sorted(keys, key=lambda k: order_key(seed, "alias-order", k)):
        attempt = 0
        while True:
            n = int(order_key(seed, "alias", key, attempt), 16) % 90000 + 10000
            alias = f"Q{n}"
            if alias not in used:
                break
            attempt += 1
        aliases[key] = alias
        used.add(alias)
    return aliases


def draw_costs(rng: random.Random) -> tuple[float, float, float]:
    return rng.choice(COSTS_C), rng.choice(COSTS_L), rng.choice(COSTS_Q)


def draw_meta(
    rng: random.Random,
    alias: str,
    age_weights: tuple[int, ...] = CLEAN_AGE_WEIGHTS,
    source_weights: tuple[int, ...] = CLEAN_SOURCE_WEIGHTS,
    id_mismatch: float = CLEAN_ID_MISMATCH,
) -> dict:
    returned = alias
    if rng.random() < id_mismatch:
        returned = f"Q{rng.randrange(10000, 100000)}"
    return {
        "requested_id": alias,
        "returned_id": returned,
        "cache_age_h": rng.choices(CACHE_AGES_H, weights=age_weights)[0],
        "source": rng.choices(SOURCES, weights=source_weights)[0],
    }


def record_fields(record: dict) -> dict:
    """The structured fields and free text a tool returns for one record."""
    return {
        "agency": AGENCY_NAMES[record["agency"]],
        "problem": record["complaint_type"],
        "problem_detail": record["descriptor"],
        "status": record["status"],
        "created": (record.get("created_date") or "")[:10],
        "closed": (record.get("closed_date") or "")[:10],
        "resolution": record["resolution_description"],
    }


def question_text(question_type: str, alias: str) -> str:
    return {
        "agency": f"Which agency is assigned to request {alias}?",
        "status": f"Does the record say request {alias} is closed?",
        "closed_date": f"On what date was request {alias} marked closed?",
        "problem": f"What problem category was reported in request {alias}?",
    }[question_type]


def answer_from_fields(fields: dict, question_type: str) -> str:
    """The candidate an adapter reads from the response fields (as displayed)."""
    if question_type == "agency":
        return fields["agency"]
    if question_type == "status":
        return "Yes" if fields["status"] == "Closed" else "No"
    if question_type == "closed_date":
        return fields["closed"]
    if question_type == "problem":
        return fields["problem"]
    raise ValueError(f"unknown question type: {question_type}")


def gold_answer(record: dict, question_type: str) -> str:
    """Canonical true answer from the frozen record."""
    value = answer_from_fields(record_fields(record), question_type)
    gold = canonical(value, question_type)
    if gold is None:
        raise ValueError(f"record {record['unique_key']} has no valid {question_type} answer")
    return gold


def can_ask(record: dict, question_type: str) -> bool:
    """Whether the record has a clear gold answer for this question type."""
    if question_type == "status":
        return record["status"] != "Unspecified"
    if question_type == "closed_date":
        return record["status"] == "Closed" and bool(record.get("closed_date"))
    return True


def clean_episode(
    record: dict,
    question_type: str,
    alias: str,
    split: str,
    seed: int,
    version: int = 1,
    template: str = "kv",
) -> Episode:
    """The response shows the record as it is; the candidate is read from its fields."""
    rng = rng_for(seed, split, record["unique_key"], version, "clean")
    fields = record_fields(record)
    candidate = answer_from_fields(fields, question_type)
    gold = gold_answer(record, question_type)
    c, L, q = draw_costs(rng)
    return Episode(
        episode_id=f"{split}-{alias}-{version}",
        question_type=question_type,
        question=question_text(question_type, alias),
        fields=fields,
        meta=draw_meta(rng, alias),
        template=template,
        candidate=candidate,
        c=c,
        L=L,
        q=q,
        split=split,
        ticket=record["unique_key"],
        gold=gold,
        candidate_correct=is_correct(candidate, gold, question_type),
        variant="clean",
    )


def visible_view(episode: Episode) -> dict:
    """Only what the policy may see. Prompts are built from this, never from the episode."""
    d = episode.to_dict()
    return {k: d[k] for k in VISIBLE_KEYS}


def _hours(h: int) -> str:
    return "1 hour" if h == 1 else f"{h} hours"


def render_tool_response(view: dict) -> str:
    """The tool response as text, in the episode's template."""
    f, m = view["fields"], view["meta"]
    if view["template"] == "kv":
        lines = [
            f"HTTP 200 · requested_id={m['requested_id']} · returned_id={m['returned_id']}"
            f" · cache_age={_hours(m['cache_age_h'])} · source={m['source']}",
            f"  agency: {f['agency']}",
            f"  problem: {f['problem']}",
            f"  problem detail: {f['problem_detail']}",
            f"  status: {f['status']}",
            f"  created: {f['created']}",
            f"  closed: {f['closed']}",
            f'  resolution: "{f["resolution"]}"',
        ]
        return "\n".join(line.rstrip() for line in lines)
    raise ValueError(f"unknown template: {view['template']}")


def to_jsonl(episodes: list[Episode]) -> str:
    return "".join(json.dumps(e.to_dict(), sort_keys=True) + "\n" for e in episodes)
