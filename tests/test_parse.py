import pytest

from trustrl.parse import ACTION_TOKEN_IDS, parse_think, parse_token


def test_action_token_ids_map_to_actions():
    assert parse_token(32) == "A" and parse_token(33) == "B" and parse_token(34) == "C"
    assert set(ACTION_TOKEN_IDS.values()) == {"A", "B", "C"}


@pytest.mark.parametrize("token_id", [0, 31, 35, 362, 151643])
def test_any_other_token_is_invalid(token_id):
    assert parse_token(token_id) is None


@pytest.mark.parametrize(
    "text, action",
    [
        ("Decision: B", "B"),
        ("The agency field says DOT but the text names DEP.\nDecision: B", "B"),
        ("Fields and text agree.\n\nDecision: A\n", "A"),
        ("Check is too expensive here.\r\nDecision: C", "C"),
    ],
)
def test_valid_think_outputs(text, action):
    assert parse_think(text, truncated=False) == action


@pytest.mark.parametrize(
    "text",
    [
        "Decision: A\nDecision: B",  # two decision lines
        "Decision: B\nThat is my answer.",  # trailing text
        "decision: b",  # lowercase
        "Decision: B ",  # trailing space: not exact
        "Decision: D",  # not an action
        "I would verify this one.",  # no decision line
        "Decision: maybe\nDecision: B",  # a second decision-like line
        "",  # empty
        "   \n  ",  # only whitespace
    ],
)
def test_broken_think_outputs_are_invalid(text):
    assert parse_think(text, truncated=False) is None


def test_truncated_output_is_invalid_even_if_it_ends_well():
    assert parse_think("Long check...\nDecision: B", truncated=True) is None


def test_invalid_kinds_name_why_a_think_output_failed():
    from trustrl.parse import invalid_kind, same_line_decision

    same = "Check: the closed date is 2024-12-01, the ID matches; Decision: A"
    assert parse_think(same, False) is None  # the parser stays strict
    assert same_line_decision(same) and invalid_kind(same, False) == "same_line"
    assert invalid_kind("Check: ID matches.\nDecision: B", False) is None
    assert invalid_kind("Check: ID matches.\nDecision: B", True) == "truncated"
    assert invalid_kind("Check: ID matches, so I trust it.", False) == "other"
    assert not same_line_decision("Decision: A")  # its own line is the valid form


def test_evaluation_counts_invalid_kinds():
    from trustrl.evaluate import invalid_kinds

    rows = [
        {"output": "Check: x; Decision: A", "truncated": False},
        {"output": "Check: x\nDecision: C", "truncated": False},
        {"output": "Check: x is long", "truncated": True},
        {"output": "Check: x", "truncated": False},
    ]
    assert invalid_kinds(rows) == {"truncated": 1, "same_line": 1, "other": 1}
