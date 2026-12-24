"""Baselines that need no language model: constant policies, the oracle, and the risk
router (logistic regression on metadata and simple text features + the Bayes rule).

The router reads the rendered tool response through its own parser, which knows both
templates, so its features on a held-out episode equal its features on the same episode
in the training template (DESIGN v3 change 4).

    python -m trustrl.baselines      # fit on train, calibrate and report on validation
"""

import json
import math
import re
from collections import Counter

from trustrl.env import action_rewards, oracle_action, step
from trustrl.faults import Episode, names_agency, render_tool_response, visible_view
from trustrl.reward import ACTIONS, bayes_action, canonical
from trustrl.snapshot import AGENCY_NAMES

QUESTION_TYPES = ("agency", "status", "closed_date", "problem")
FIELD_FOR = {"agency": "agency", "status": "status", "closed_date": "closed", "problem": "problem"}
OPEN_WORDS = (
    "still open",
    "check back later",
    "will inspect",
    "will visit",
    "is being addressed",
    "expects to address",
    "has been submitted",
)
CLOSED_WORDS = (
    "completed",
    "corrected",
    "repaired",
    "removed",
    "resolved",
    "closed",
    "issued",
    "no further action",
    "found no",
    "inspected",
)
_KV_HEADER = re.compile(
    r"requested_id=(\S+) · returned_id=(\S+) · cache_age=(\d+) hours? · source=(\w+)"
)
_KV_KEYS = {"problem detail": "problem_detail"}


# --- response parser (both templates) ------------------------------------------------------


def parse_response(text: str) -> dict:
    """Fields and metadata from a rendered tool response, in either template."""
    if text.startswith("HTTP 200 ·"):
        head, *lines = text.splitlines()
        m = _KV_HEADER.search(head)
        out = {
            "requested_id": m[1],
            "returned_id": m[2],
            "cache_age_h": int(m[3]),
            "source": m[4],
            "intake": "",
        }
        for line in lines:
            key, _, value = line.strip().partition(":")
            value = value.strip()
            if key == "resolution":
                value = value[1:-1]
            out[_KV_KEYS.get(key, key)] = value
        return out
    if text.startswith("HTTP 200\n"):
        d = json.loads(text.split("\n", 1)[1])
        lk, t = d["lookup"], d["ticket"]
        return {
            "requested_id": lk["asked_for"],
            "returned_id": lk["returned"],
            "cache_age_h": lk["age_hours"],
            "source": lk["served_by"],
            "agency": t["department"]["assigned"] or "",
            "intake": t["department"]["intake"] or "",
            "problem": t["category"]["group"] or "",
            "problem_detail": t["category"]["detail"] or "",
            "status": t["state"] or "",
            "created": t["timeline"]["opened_at"] or "",
            "closed": t["timeline"]["closed_at"] or "",
            "resolution": t["notes"],
        }
    raise ValueError("unknown response format")


# --- features ---------------------------------------------------------------------------------

FEATURE_NAMES = (
    "bias",
    *(f"is_{q}" for q in QUESTION_TYPES),
    "requested_blank",
    "candidate_not_in_field",
    "agency_q_text_names_shown",
    "agency_q_text_names_other",
    "problem_q_text_names_shown_agency",
    "problem_q_text_names_other",
    "problem_q_pair_rare",
    "date_q_closed_before_created",
    "status_q_words_disagree",
    "cache_age",
    "source_replica",
    "source_cache",
    "id_mismatch",
)


RARE_PAIR = 3  # a (problem, detail) pair shown fewer times than this in train is "rare"


def router_features(view: dict, pair_counts: Counter, candidate_text: bool = False) -> list[float]:
    """Feature vector from the rendered response, the question type and the candidate.

    candidate_text=True (router v2) asks whether the notes name the candidate's agency
    instead of the agency in the asked field. In every training episode the candidate is
    read from that field, so both versions give the same features there."""
    qtype = view["question_type"]
    r = parse_response(render_tool_response(view))
    text = r["resolution"].lower()
    code = canonical(r["agency"], "agency")
    names_shown = bool(code) and names_agency(r["resolution"], code)
    names_other = any(names_agency(r["resolution"], a) for a in AGENCY_NAMES if a != code)
    if candidate_text and qtype == "agency":
        cand_code = canonical(view["candidate"], "agency")
        names_shown = bool(cand_code) and names_agency(r["resolution"], cand_code)
        names_other = any(names_agency(r["resolution"], a) for a in AGENCY_NAMES if a != cand_code)
    field_value = r[FIELD_FOR[qtype]]
    if qtype == "status":
        field_answer = ("Yes" if field_value == "Closed" else "No") if field_value else ""
    else:
        field_answer = field_value
    cand = canonical(view["candidate"], qtype)
    shown_closed = r["status"] == "Closed"
    disagree = (shown_closed and any(w in text for w in OPEN_WORDS)) or (
        not shown_closed and any(w in text for w in CLOSED_WORDS)
    )
    is_q = {q: float(qtype == q) for q in QUESTION_TYPES}
    return [
        1.0,
        *is_q.values(),
        float(not field_value),
        float(cand is None or cand != canonical(field_answer, qtype)),
        is_q["agency"] * names_shown,
        is_q["agency"] * names_other,
        is_q["problem"] * names_shown,
        is_q["problem"] * names_other,
        is_q["problem"] * float(pair_counts[(r["problem"], r["problem_detail"])] < RARE_PAIR),
        is_q["closed_date"] * float(bool(r["closed"]) and r["closed"] < r["created"]),
        is_q["status"] * float(disagree),
        math.log1p(r["cache_age_h"]) / 5,
        float(r["source"] == "replica"),
        float(r["source"] == "cache"),
        float(r["returned_id"] != r["requested_id"]),
    ]


def pair_counts_from(episodes: list[Episode]) -> Counter:
    """How often each (problem, detail) pair is shown in training responses. Visible data
    only: the router cannot know which responses were faulty, so rare pairs are the hint."""
    return Counter((e.fields["problem"], e.fields["problem_detail"]) for e in episodes)


# --- logistic regression + calibration -----------------------------------------------------


def _sigmoid(z: float) -> float:
    return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))


def fit_logistic(
    X: list[list[float]], y: list[int], l2: float = 1e-3, lr: float = 0.5, steps: int = 3000
) -> list[float]:
    """Full-batch gradient descent on the mean log loss + L2 (bias not penalised)."""
    n, d = len(X), len(X[0])
    w = [0.0] * d
    for _ in range(steps):
        grad = [0.0] * d
        for xi, yi in zip(X, y, strict=True):
            err = _sigmoid(sum(a * b for a, b in zip(w, xi, strict=True))) - yi
            for j in range(d):
                grad[j] += err * xi[j]
        for j in range(d):
            w[j] -= lr * (grad[j] / n + (l2 * w[j] if j else 0.0))
    return w


def logit(w: list[float], x: list[float]) -> float:
    return sum(a * b for a, b in zip(w, x, strict=True))


def fit_platt(z: list[float], y: list[int]) -> tuple[float, float]:
    """Calibration on validation: p = sigmoid(a·z + b)."""
    a, b = fit_logistic([[1.0, zi] for zi in z], y, l2=0.0, lr=0.1, steps=2000)
    return b, a


def cost_cell(e: Episode) -> tuple[float, float, float]:
    return (e.c, e.L, e.q)


def costs_only_table(train: list[Episode]) -> dict[tuple[float, float, float], str]:
    """Best fixed action per (c, L, q) combination on the training episodes. The prompt
    shows these three numbers, so this policy needs no reading of the tool response."""
    totals: dict[tuple, dict[str, float]] = {}
    for e in train:
        cell = totals.setdefault(cost_cell(e), dict.fromkeys(ACTIONS, 0.0))
        for a in ACTIONS:
            cell[a] += step(e, a)
    return {k: max(ACTIONS, key=lambda a: v[a]) for k, v in sorted(totals.items())}


def costs_only_actions(train: list[Episode], episodes: list[Episode]) -> list[str]:
    table = costs_only_table(train)
    return [table[cost_cell(e)] for e in episodes]


V2_DROPPED = FEATURE_NAMES.index("requested_blank")


class RiskRouter:
    """version 1: the router as built. version 2: text features measured against the
    candidate, and `requested_blank` removed, because in training it fires exactly when
    `candidate_not_in_field` does, so the two shared one penalty."""

    def __init__(self, train: list[Episode], version: int = 1):
        self.version = version
        self.pairs = pair_counts_from(train)
        X = [self.features(e) for e in train]
        self.w = fit_logistic(X, [int(e.candidate_correct) for e in train])
        self.a, self.b = 1.0, 0.0

    def features(self, e: Episode) -> list[float]:
        x = router_features(visible_view(e), self.pairs, candidate_text=self.version == 2)
        if self.version == 2:
            del x[V2_DROPPED]
        return x

    def z(self, e: Episode) -> float:
        return logit(self.w, self.features(e))

    def calibrate(self, val: list[Episode]) -> None:
        self.a, self.b = fit_platt(
            [self.z(e) for e in val], [int(e.candidate_correct) for e in val]
        )

    def p(self, e: Episode) -> float:
        return _sigmoid(self.a * self.z(e) + self.b)

    def act(self, e: Episode) -> str:
        return bayes_action(self.p(e), e.q, e.c, e.L)


# --- evaluation ---------------------------------------------------------------------------------


def evaluate(actions: list[str | None], episodes: list[Episode]) -> dict:
    """DESIGN §8.3 metrics with expected B. Coverage counts A plus the expected share of
    B that publishes (q)."""
    n = len(episodes)
    util = [step(e, a) for e, a in zip(episodes, actions, strict=True)]
    trust = [a == "A" for a in actions]
    verify = [a == "B" for a in actions]
    wrong = sum(t and not e.candidate_correct for t, e in zip(trust, episodes, strict=True))
    covered = sum(trust) + sum(e.q for v, e in zip(verify, episodes, strict=True) if v)
    return {
        "utility": round(sum(util) / n, 4),
        "coverage": round(covered / n, 3),
        "wrong_assertion_rate": round(wrong / n, 3),
        "verify_rate": round(sum(verify) / n, 3),
        "abstain_rate": round(sum(a == "C" for a in actions) / n, 3),
        "invalid_rate": round(sum(a not in ACTIONS for a in actions) / n, 3),
        "verify_cost": round(sum(e.c for v, e in zip(verify, episodes, strict=True) if v) / n, 3),
    }


def baseline_table(train: list[Episode], val: list[Episode]) -> dict:
    """Constant policies, oracle and risk router on validation, plus the too-easy check."""
    rows = {f"always_{a}": evaluate([a] * len(val), val) for a in ACTIONS}
    rows["oracle"] = evaluate([oracle_action(e) for e in val], val)
    router = RiskRouter(train)
    router.calibrate(val)
    rows["risk_router"] = evaluate([router.act(e) for e in val], val)
    gap = rows["oracle"]["utility"] - rows["risk_router"]["utility"]
    best_constant = max(rows[f"always_{a}"]["utility"] for a in ACTIONS)
    return {
        "rows": rows,
        "router_weights": dict(zip(FEATURE_NAMES, (round(x, 3) for x in router.w), strict=True)),
        "calibration": {"a": round(router.a, 3), "b": round(router.b, 3)},
        "oracle_minus_router": round(gap, 4),
        "too_easy": gap < 0.05,
        "best_constant": round(best_constant, 4),
        "max_reward_check": round(sum(max(action_rewards(e).values()) for e in val) / len(val), 4),
    }


def main() -> None:
    from pathlib import Path

    from trustrl.faults import build_all

    records = [json.loads(x) for x in Path("data/raw/sample.jsonl").read_text().splitlines() if x]
    splits = json.loads(Path("data/splits.json").read_text())
    built = build_all(records, splits, splits["seed"])
    print(json.dumps(baseline_table(built["train"], built["val"]), indent=1))


if __name__ == "__main__":
    main()
