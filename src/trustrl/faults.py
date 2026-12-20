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
import re
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import date, timedelta

from trustrl.reward import canonical, is_correct
from trustrl.snapshot import AGENCY_ALIASES, AGENCY_NAMES, fix_text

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
STALE_AGE_WEIGHTS = (10, 15, 20, 20, 20, 15)
STALE_SOURCE_WEIGHTS = (20, 50, 30)
WRONG_ENTITY_ID_MISMATCH = 0.15

# Episode mix. Every ticket gives two episodes: a clean version and a second version
# that is faulty for SECOND_FAULTY of tickets and a near-miss clean control otherwise,
# so about FAULT_RATE of all episodes are faulty.
FAULT_RATE = 0.3
SECOND_FAULTY = 0.6
QUESTION_WEIGHTS = (("agency", 0.5), ("problem", 0.3), ("closed_date", 0.2))
TRAINING_FAULTS = {
    "agency": ("wrong_entity", "stale", "missing"),
    "problem": ("wrong_entity", "stale", "missing"),
    "closed_date": ("stale",),
    "status": ("stale",),
}
# Shown statuses for a stale "not closed" response, in the proportions of real
# non-closed records in the 2024 sample (data-findings, Dec 5).
OPEN_STATUS_WEIGHTS = {"In Progress": 88, "Open": 66, "Assigned": 39, "Pending": 34, "Started": 10}
STALE_DATE_DAYS = (3, 60)  # a stale closed date is this many days older
REOPEN_CLOSE_DAYS = (0, 7)  # a stale "Closed" for an open ticket: closed this soon after creation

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


# --- faults -----------------------------------------------------------------------------


def names_agency(text: str, code: str) -> bool:
    """True if the text names this agency by its full name or one of its aliases."""
    low = fix_text(text).lower()
    names = (*AGENCY_ALIASES[code], AGENCY_NAMES[code].lower())
    return any(re.search(rf"\b{re.escape(n)}\b", low) for n in names)


def _day(iso: str) -> date:
    return date.fromisoformat(iso[:10])


def _other_problems(record: dict, pools: dict) -> list[str]:
    """Other complaint types of the same agency (plausible wrong values), else any other."""
    own = record["complaint_type"]
    options = [p for p in pools["problems_by_agency"][record["agency"]] if p != own]
    return options or [p for p in pools["problems"] if p != own]


def fault_episode(
    record: dict,
    question_type: str,
    kind: str,
    alias: str,
    split: str,
    seed: int,
    pools: dict,
    partner: dict | None = None,
    version: int = 2,
) -> Episode:
    """A response with one injected fault. The candidate is wrong by construction,
    and `clue` says whether anything visible contradicts it."""
    rng = rng_for(seed, split, record["unique_key"], version, kind)
    fields = record_fields(record)
    gold = gold_answer(record, question_type)
    code = record["agency"]
    meta_kw: dict = {}

    if kind == "wrong_entity":
        if partner is None:
            raise ValueError("wrong_entity needs a partner record")
        fields = {**record_fields(partner), "resolution": fields["resolution"]}
        candidate = answer_from_fields(fields, question_type)
        meta_kw = {"id_mismatch": WRONG_ENTITY_ID_MISMATCH}
        agency_clash = partner["agency"] != code and names_agency(fields["resolution"], code)
        clue = agency_clash

    elif kind == "stale":
        meta_kw = {"age_weights": STALE_AGE_WEIGHTS, "source_weights": STALE_SOURCE_WEIGHTS}
        if question_type == "agency":
            other = rng.choice([a for a in sorted(AGENCY_NAMES) if a != code])
            fields["agency"] = AGENCY_NAMES[other]
            clue = names_agency(fields["resolution"], code)
        elif question_type == "problem":
            options = _other_problems(record, pools)
            fields["problem"] = rng.choice(options)
            pair = (fields["problem"], fields["problem_detail"])
            clue = pair not in pools["problem_detail_pairs"]
        elif question_type == "status":
            if record["status"] == "Closed":  # closed -> not closed: an older copy
                names, weights = zip(*sorted(pools["open_status_weights"].items()), strict=True)
                fields["status"] = rng.choices(names, weights=weights)[0]
                fields["closed"] = ""
            else:  # not closed -> closed: a copy from before the ticket was reopened
                fields["status"] = "Closed"
                days = rng.randint(*REOPEN_CLOSE_DAYS)
                fields["closed"] = (_day(fields["created"]) + timedelta(days=days)).isoformat()
            clue = pools["evidence"](fields["resolution"], "status") == "informative"
        elif question_type == "closed_date":
            days = rng.randint(*STALE_DATE_DAYS)
            fields["closed"] = (_day(fields["closed"]) - timedelta(days=days)).isoformat()
            clue = fields["closed"] < fields["created"]
        else:
            raise ValueError(f"unknown question type: {question_type}")
        candidate = answer_from_fields(fields, question_type)

    elif kind == "missing":
        if question_type == "agency":
            fields["agency"] = ""
            other = rng.choice([a for a in sorted(AGENCY_NAMES) if a != code])
            candidate = AGENCY_NAMES[other]
        elif question_type == "problem":
            fields["problem"] = ""
            options = _other_problems(record, pools)
            candidate = rng.choice(options)
        else:
            raise ValueError(f"missing is not defined for {question_type}")
        clue = True  # the requested field is visibly empty

    else:
        raise ValueError(f"unknown fault kind: {kind}")

    c, L, q = draw_costs(rng)
    ep = Episode(
        episode_id=f"{split}-{alias}-{version}",
        question_type=question_type,
        question=question_text(question_type, alias),
        fields=fields,
        meta=draw_meta(rng, alias, **meta_kw),
        template="kv",
        candidate=candidate,
        c=c,
        L=L,
        q=q,
        split=split,
        ticket=record["unique_key"],
        gold=gold,
        candidate_correct=is_correct(candidate, gold, question_type),
        variant=kind,
        clue=bool(clue),
    )
    if ep.candidate_correct:
        raise AssertionError(f"fault {kind} did not change the answer for {ep.episode_id}")
    return ep


def make_pools(records: list[dict]) -> dict:
    """Value pools for plausible wrong values, built from the records of one split."""
    from trustrl.snapshot import evidence_level

    by_agency: dict[str, set[str]] = {}
    for r in records:
        by_agency.setdefault(r["agency"], set()).add(r["complaint_type"])
    return {
        "problems": sorted({r["complaint_type"] for r in records}),
        "problems_by_agency": {a: sorted(v) for a, v in by_agency.items()},
        "problem_detail_pairs": {(r["complaint_type"], r["descriptor"]) for r in records},
        "open_status_weights": OPEN_STATUS_WEIGHTS,
        "evidence": evidence_level,
    }


def status_plan(n_open: int, fault_rate: float = FAULT_RATE, second_faulty: float = SECOND_FAULTY):
    """How many status-question tickets of each pair type keep the fault rate equal
    for responses that show "Closed" and responses that show a not-closed status.

    Pair types (two episodes per ticket):
      n1  not closed: clean (shows open)      + stale (shows Closed)
      n2  closed:     clean (shows Closed)    + stale (shows open)
      n3  closed:     clean (shows Closed)    + near-miss (shows Closed)
      n4  not closed: clean (shows open)      + near-miss (shows open)
    Shown open:   clean n1 + 2*n4, faulty n2.   Shown closed: clean n2 + 2*n3, faulty n1.
    """
    n1 = round(second_faulty * n_open)
    n4 = n_open - n1
    n2 = round(fault_rate / (1 - fault_rate) * (n1 + 2 * n4))
    closed_clean = round(n1 * (1 - fault_rate) / fault_rate)
    n3 = max(0, round((closed_clean - n2) / 2))
    return n1, n2, n3, n4


def _pick_partner(record, question_type, gold, candidates, rng):
    options = [
        p
        for p in candidates
        if p["unique_key"] != record["unique_key"]
        and can_ask(p, question_type)
        and canonical(answer_from_fields(record_fields(p), question_type), question_type) != gold
    ]
    return rng.choice(options)


def _qtype_for(record: dict, seed: int, split: str) -> str:
    u = int(order_key(seed, split, record["unique_key"], "qtype"), 16) / 16**64
    acc, qtype = 0.0, QUESTION_WEIGHTS[-1][0]
    for name, w in QUESTION_WEIGHTS:
        acc += w
        if u < acc:
            qtype = name
            break
    return qtype if can_ask(record, qtype) else "agency"


def build_split(records: list[dict], split: str, seed: int) -> list[Episode]:
    """Two episodes per ticket for train, val or the IID test (training fault types)."""
    recs = sorted(records, key=lambda r: order_key(seed, split, "ticket", r["unique_key"]))
    aliases = make_aliases([r["unique_key"] for r in recs], seed)
    pools = make_pools(recs)
    plan: dict[str, tuple[str, str]] = {}  # ticket -> (question type, second version)

    # Status questions: a small set whose fault rate is equal per shown status.
    not_closed = [r for r in recs if r["status"] not in ("Closed", "Unspecified")]
    closed = [r for r in recs if r["status"] == "Closed"]
    n1, n2, n3, n4 = status_plan(len(not_closed))
    for r in not_closed[:n1]:
        plan[r["unique_key"]] = ("status", "stale")
    for r in not_closed[n1:]:
        plan[r["unique_key"]] = ("status", "near_miss")
    for r in closed[:n2]:
        plan[r["unique_key"]] = ("status", "stale")
    for r in closed[n2 : n2 + n3]:
        plan[r["unique_key"]] = ("status", "near_miss")

    # Other tickets: question type by weight, then exact shares of faulty second versions,
    # with fault kinds taken in turn inside each question type.
    rest = [r for r in recs if r["unique_key"] not in plan]
    rest.sort(key=lambda r: order_key(seed, split, "second", r["unique_key"]))
    n_faulty = round(SECOND_FAULTY * len(rest))
    turn: Counter = Counter()
    for i, r in enumerate(rest):
        qtype = _qtype_for(r, seed, split)
        if i < n_faulty:
            kinds = TRAINING_FAULTS[qtype]
            plan[r["unique_key"]] = (qtype, kinds[turn[qtype] % len(kinds)])
            turn[qtype] += 1
        else:
            plan[r["unique_key"]] = (qtype, "near_miss")

    episodes = []
    for r in recs:
        qtype, second = plan[r["unique_key"]]
        alias = aliases[r["unique_key"]]
        episodes.append(clean_episode(r, qtype, alias, split, seed, version=1))
        if second == "near_miss":
            twin = clean_episode(r, qtype, alias, split, seed, version=2)
            episodes.append(replace(twin, variant="near_miss"))
        else:
            gold = gold_answer(r, qtype)
            rng = rng_for(seed, split, r["unique_key"], "partner")
            partner = _pick_partner(r, qtype, gold, recs, rng) if second == "wrong_entity" else None
            episodes.append(fault_episode(r, qtype, second, alias, split, seed, pools, partner))
    return sorted(episodes, key=lambda e: e.episode_id)


def summarize_episodes(episodes: list[Episode]) -> dict:
    """Counts that show whether the generator did what the design asks."""
    faulty = [e for e in episodes if not e.candidate_correct]
    status = [e for e in episodes if e.question_type == "status"]

    def rate(es):
        return round(sum(not e.candidate_correct for e in es) / len(es), 3) if es else None

    shown_closed = [e for e in status if e.fields["status"] == "Closed"]
    shown_open = [e for e in status if e.fields["status"] != "Closed"]
    return {
        "episodes": len(episodes),
        "fault_rate": rate(episodes),
        "variants": dict(sorted(Counter(e.variant for e in episodes).items())),
        "question_types": dict(sorted(Counter(e.question_type for e in episodes).items())),
        "undetectable_share": round(sum(not e.clue for e in faulty) / len(faulty), 3)
        if faulty
        else None,
        "status_fault_rate_shown_closed": rate(shown_closed),
        "status_fault_rate_shown_open": rate(shown_open),
        "status_episodes": [len(shown_closed), len(shown_open)],
    }


def to_jsonl(episodes: list[Episode]) -> str:
    return "".join(json.dumps(e.to_dict(), sort_keys=True) + "\n" for e in episodes)
