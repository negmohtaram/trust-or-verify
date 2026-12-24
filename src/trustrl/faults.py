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
# Near-miss surface changes. A near-miss is a clean episode whose text looks suspicious;
# the same changes are applied to faulty episodes at the same rate, so a changed surface
# says nothing about the label.
PERTURBATIONS = ("alias", "referral")
REFERRAL_SENTENCE = "The request was first received by the {other} and referred for action."
# Held-out fault (test only): the candidate comes from a related but wrong field, inside a
# nested JSON template with other field names. The true field is hidden in this share of
# drift episodes, close to the undetectable share of training faults.
HELDOUT_FAULT = "schema_drift"
DRIFT_HIDE_TRUE = 0.06
INTAKE_SAME_AGENCY = 0.5  # nested template: share of responses whose intake = assigned agency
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


# Nested-template variants for the field-name test. Only "nested" is used to build splits;
# the others re-render cue-test episodes. "+rev" prints the two department keys in reverse.
DEPARTMENT_KEYS = {
    "nested": ("assigned", "intake"),
    "nested_syn": ("responsible", "received_by"),
    "nested_legend": ("field_a", "field_b"),
}
LEGEND = {
    "field_a": "agency assigned to the request",
    "field_b": "agency that received the request",
}


def department(template: str, agency, intake) -> dict:
    name, _, rev = template.partition("+")
    first, second = DEPARTMENT_KEYS[name]
    pairs = [(first, agency), (second, intake)]
    return dict(reversed(pairs) if rev == "rev" else pairs)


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
    if view["template"].split("+")[0] in DEPARTMENT_KEYS:

        def v(x):
            return x if x else None

        body = {
            "lookup": {
                "asked_for": m["requested_id"],
                "returned": m["returned_id"],
                "age_hours": m["cache_age_h"],
                "served_by": m["source"],
            },
            "ticket": {
                "department": department(view["template"], v(f["agency"]), v(f.get("intake"))),
                "category": {"group": v(f["problem"]), "detail": v(f["problem_detail"])},
                "state": v(f["status"]),
                "timeline": {"opened_at": v(f["created"]), "closed_at": v(f["closed"])},
                "notes": f["resolution"],
            },
        }
        if view["template"].startswith("nested_legend"):
            body["ticket"]["legend"] = LEGEND
        return "HTTP 200\n" + json.dumps(body, indent=1, ensure_ascii=False)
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


# --- near-miss surface changes ---------------------------------------------------------


def _agency_mentions(text: str, code: str) -> list[re.Match]:
    """Matches of this agency's names in the text, longest first at each position."""
    names = sorted({*AGENCY_ALIASES[code], AGENCY_NAMES[code].lower()}, key=len, reverse=True)
    pattern = re.compile(r"\b(" + "|".join(re.escape(n) for n in names) + r")\b", re.IGNORECASE)
    return list(pattern.finditer(text))


def perturb_text(text: str, code: str, kind: str, rng: random.Random) -> str | None:
    """Change the surface of a resolution text without changing what it says about the
    record. Returns None if the change does not apply to this text.

    alias:    the first mention of the record's own agency switches form
              (full name -> code, code or short name -> full name).
    referral: a sentence says another agency received the request first.
    """
    if kind == "alias":
        found = _agency_mentions(text, code)
        if not found:
            return None
        m = found[0]
        new = AGENCY_NAMES[code] if m.group(0).lower() == code.lower() else code
        if m.group(0).lower() == new.lower():
            return None
        return text[: m.start()] + new + text[m.end() :]
    if kind == "referral":
        other = rng.choice([a for a in sorted(AGENCY_NAMES) if a != code])
        return text.rstrip() + " " + REFERRAL_SENTENCE.format(other=AGENCY_NAMES[other])
    raise ValueError(f"unknown perturbation: {kind}")


def choose_perturbation(record: dict, question_type: str, rng: random.Random):
    """Pick a surface change that applies to this record: (kind, record with new text)."""
    options = ["referral"]
    if question_type == "agency" and _agency_mentions(
        record["resolution_description"], record["agency"]
    ):
        options.append("alias")
    kind = rng.choice(options)
    text = perturb_text(record["resolution_description"], record["agency"], kind, rng)
    if text is None:  # alias did not apply after all
        kind = "referral"
        text = perturb_text(record["resolution_description"], record["agency"], kind, rng)
    return kind, {**record, "resolution_description": text}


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

    perturb_faulty = _matched_perturbation_set(plan, seed, split)
    episodes = []
    for r in recs:
        qtype, second = plan[r["unique_key"]]
        alias = aliases[r["unique_key"]]
        episodes.append(clean_episode(r, qtype, alias, split, seed, version=1))
        rng = rng_for(seed, split, r["unique_key"], "perturb")
        if second == "near_miss":
            kind, changed = choose_perturbation(r, qtype, rng)
            twin = clean_episode(changed, qtype, alias, split, seed, version=2)
            episodes.append(replace(twin, variant="near_miss", perturbation=kind))
            continue
        kind, source = None, r
        if r["unique_key"] in perturb_faulty:
            kind, source = choose_perturbation(r, qtype, rng)
        gold = gold_answer(r, qtype)
        prng = rng_for(seed, split, r["unique_key"], "partner")
        partner = _pick_partner(r, qtype, gold, recs, prng) if second == "wrong_entity" else None
        ep = fault_episode(source, qtype, second, alias, split, seed, pools, partner)
        episodes.append(replace(ep, perturbation=kind))
    return sorted(episodes, key=lambda e: e.episode_id)


def _matched_perturbation_set(plan: dict, seed: int, split: str) -> set[str]:
    """Faulty tickets that get a surface change, so the share of changed texts is the
    same among clean and faulty episodes (every near-miss is changed, clean v1 never)."""
    near = [k for k, (_, second) in plan.items() if second == "near_miss"]
    faulty = sorted(
        (k for k, (_, second) in plan.items() if second != "near_miss"),
        key=lambda k: order_key(seed, split, "perturb-faulty", k),
    )
    share = len(near) / (len(plan) + len(near))
    return set(faulty[: round(share * len(faulty))])


# --- held-out test: schema drift ---------------------------------------------------------


def related_agencies(records: list[dict]) -> dict[str, str]:
    """For each agency, the other agency its texts name most often (real referral wording).
    Used as the plausible "intake" agency in the nested template."""
    counts: dict[str, Counter] = {a: Counter() for a in AGENCY_NAMES}
    for r in records:
        for other in AGENCY_NAMES:
            if other != r["agency"] and names_agency(r["resolution_description"], other):
                counts[r["agency"]][other] += 1
    codes = sorted(AGENCY_NAMES)
    out = {}
    for a in codes:
        if counts[a]:
            out[a] = sorted(counts[a].items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        else:
            out[a] = codes[(codes.index(a) + 1) % len(codes)]
    return out


def can_drift(record: dict, question_type: str) -> bool:
    """Whether the related-but-wrong field really gives a different answer."""
    if question_type == "agency":
        return True
    if question_type == "problem":
        return canonical(record["descriptor"], "problem") != canonical(
            record["complaint_type"], "problem"
        )
    if question_type == "closed_date":
        return (
            can_ask(record, "closed_date")
            and record["created_date"][:10] != (record["closed_date"][:10])
        )
    return False


def _with_intake(ep: Episode, intake: str) -> Episode:
    return replace(ep, fields={**ep.fields, "intake": intake}, template="nested")


def drift_episode(
    record: dict, question_type: str, alias: str, seed: int, related: dict, version: int = 2
) -> Episode:
    """Held-out fault: the candidate is read from a related but wrong field.

    agency      -> the intake agency (who received the request), not the assigned one
    problem     -> the problem detail, not the problem category
    closed_date -> the opened date, not the closed date
    In DRIFT_HIDE_TRUE of cases the true field is empty, so nothing contradicts the candidate.
    """
    split = "heldout_test"
    base = clean_episode(record, question_type, alias, split, seed, version=version)
    rng = rng_for(seed, split, record["unique_key"], version, HELDOUT_FAULT)
    fields = {**base.fields, "intake": AGENCY_NAMES[related[record["agency"]]]}
    source = {"agency": "intake", "problem": "problem_detail", "closed_date": "created"}
    target = {"agency": "agency", "problem": "problem", "closed_date": "closed"}
    candidate = fields[source[question_type]]
    hidden = rng.random() < DRIFT_HIDE_TRUE
    if hidden:
        fields[target[question_type]] = ""
    ep = replace(
        base,
        fields=fields,
        template="nested",
        candidate=candidate,
        candidate_correct=is_correct(candidate, base.gold, question_type),
        variant=HELDOUT_FAULT,
        clue=not hidden,
    )
    if ep.candidate_correct:
        raise AssertionError(f"drift did not change the answer for {ep.episode_id}")
    return ep


def build_heldout(records: list[dict], seed: int, related: dict) -> list[Episode]:
    """Two episodes per ticket in the nested template: clean + schema drift (60%) or
    clean + near-miss (40%). No training fault type and no status questions."""
    split = "heldout_test"
    recs = sorted(records, key=lambda r: order_key(seed, split, "ticket", r["unique_key"]))
    aliases = make_aliases([r["unique_key"] for r in recs], seed)
    order = sorted(recs, key=lambda r: order_key(seed, split, "second", r["unique_key"]))
    n_faulty = round(SECOND_FAULTY * len(order))
    plan = {}
    for i, r in enumerate(order):
        qtype = _qtype_for(r, seed, split)
        if i < n_faulty:
            if not can_drift(r, qtype):
                qtype = "agency"
            plan[r["unique_key"]] = (qtype, HELDOUT_FAULT)
        else:
            plan[r["unique_key"]] = (qtype, "near_miss")
    perturb_faulty = _matched_perturbation_set(plan, seed, split)

    def intake(r, version):
        same = rng_for(seed, split, r["unique_key"], version, "intake").random()
        code = r["agency"] if same < INTAKE_SAME_AGENCY else related[r["agency"]]
        return AGENCY_NAMES[code]

    episodes = []
    for r in recs:
        qtype, second = plan[r["unique_key"]]
        alias = aliases[r["unique_key"]]
        episodes.append(_with_intake(clean_episode(r, qtype, alias, split, seed, 1), intake(r, 1)))
        rng = rng_for(seed, split, r["unique_key"], "perturb")
        if second == "near_miss":
            kind, changed = choose_perturbation(r, qtype, rng)
            twin = _with_intake(clean_episode(changed, qtype, alias, split, seed, 2), intake(r, 2))
            episodes.append(replace(twin, variant="near_miss", perturbation=kind))
            continue
        kind, source = None, r
        if r["unique_key"] in perturb_faulty:
            kind, source = choose_perturbation(r, qtype, rng)
        ep = drift_episode(source, qtype, alias, seed, related)
        episodes.append(replace(ep, perturbation=kind))
    return sorted(episodes, key=lambda e: e.episode_id)


def build_all(records: list[dict], splits: dict, seed: int) -> dict[str, list[Episode]]:
    """Episodes for every split. `records` is the whole frozen sample; `splits` is the
    content of data/splits.json."""
    by_key = {r["unique_key"]: r for r in records}
    related = related_agencies(records)
    out = {}
    for name, keys in splits["splits"].items():
        recs = [by_key[k] for k in keys]
        out[name] = (
            build_heldout(recs, seed, related)
            if name == "heldout_test"
            else (build_split(recs, name, seed))
        )
    return out


def summarize_episodes(episodes: list[Episode]) -> dict:
    """Counts that show whether the generator did what the design asks."""
    faulty = [e for e in episodes if not e.candidate_correct]
    status = [e for e in episodes if e.question_type == "status"]

    def rate(es):
        return round(sum(not e.candidate_correct for e in es) / len(es), 3) if es else None

    shown_closed = [e for e in status if e.fields["status"] == "Closed"]
    shown_open = [e for e in status if e.fields["status"] != "Closed"]
    changed = [e for e in episodes if e.perturbation]
    clean_all = [e for e in episodes if e.candidate_correct]

    def share(es):
        return round(sum(e.perturbation is not None for e in es) / len(es), 3) if es else None

    return {
        "episodes": len(episodes),
        "fault_rate": rate(episodes),
        "templates": dict(sorted(Counter(e.template for e in episodes).items())),
        "perturbations": dict(sorted(Counter(e.perturbation for e in changed).items())),
        "changed_share_clean": share(clean_all),
        "changed_share_faulty": share(faulty),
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


# --- audit and command line ----------------------------------------------------------------

AUDIT_QUOTA = {"clean": 8, "near_miss": 8, "wrong_entity": 8, "stale": 10, "missing": 6}


def audit_sample(episodes: list[Episode], seed: int, quota: dict = AUDIT_QUOTA) -> list[Episode]:
    """A stratified hand-audit sample: a fixed number per variant, spread over question
    types (round-robin), chosen in a seeded order."""
    picked = []
    for variant, n in quota.items():
        pool = sorted(
            (e for e in episodes if e.variant == variant),
            key=lambda e: order_key(seed, "audit", e.episode_id),
        )
        by_type: dict[str, list[Episode]] = {}
        for e in pool:
            by_type.setdefault(e.question_type, []).append(e)
        types = sorted(by_type)
        i = 0
        while len([p for p in picked if p.variant == variant]) < n and any(by_type.values()):
            t = types[i % len(types)]
            if by_type[t]:
                picked.append(by_type[t].pop(0))
            i += 1
    return picked


def render_audit(episodes: list[Episode]) -> str:
    """Markdown: what the model sees, then the hidden truth, for each audited episode."""
    out = ["# Generator audit", ""]
    for i, e in enumerate(episodes, 1):
        view = visible_view(e)
        out += [
            f"## {i}. {e.episode_id} · {e.question_type}",
            "",
            f"**Question:** {e.question}  ",
            f"**Candidate:** {e.candidate}  ",
            f"**Costs:** c = {e.c}, L = {e.L}, q = {e.q}",
            "",
            "```text",
            render_tool_response(view),
            "```",
            "",
            f"Hidden: gold `{e.gold}` · correct {e.candidate_correct} · variant {e.variant}"
            f" · change {e.perturbation} · clue {e.clue}",
            "",
            "Audit: [ ] label right  [ ] clue label right  [ ] looks natural",
            "",
        ]
    return "\n".join(out)


def main() -> None:
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Build episodes for every split.")
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--sample", type=Path, default=Path("data/raw/sample.jsonl"))
    parser.add_argument("--splits", type=Path, default=Path("data/splits.json"))
    parser.add_argument("--out", type=Path, default=Path("outputs/episodes"))
    parser.add_argument("--summary", type=Path, default=Path("data/episodes_summary.json"))
    parser.add_argument("--audit", type=int, default=0, help="write a 40-episode train audit")
    parser.add_argument(
        "--check", action="store_true", help="compare hashes with the summary, do not write it"
    )
    args = parser.parse_args()

    records = [json.loads(line) for line in args.sample.read_text().splitlines() if line]
    splits = json.loads(args.splits.read_text())
    built = build_all(records, splits, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"seed": args.seed, "splits": {}}
    for name, eps in built.items():
        text = to_jsonl(eps)
        (args.out / f"{name}.jsonl").write_text(text)
        summary["splits"][name] = {
            **summarize_episodes(eps),
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
        }
    if args.check:
        expected = json.loads(args.summary.read_text())["splits"]
        bad = [n for n, v in summary["splits"].items() if v["sha256"] != expected[n]["sha256"]]
        print("episodes match the committed summary" if not bad else f"MISMATCH: {bad}")
        raise SystemExit(1 if bad else 0)
    args.summary.write_text(json.dumps(summary, indent=1) + "\n")
    if args.audit:
        sample = audit_sample(built["train"], args.seed)[: args.audit]
        (args.out / "audit-train.md").write_text(render_audit(sample))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
