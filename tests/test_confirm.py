from pathlib import Path

import pytest

from trustrl.data import CONFIRM_SPLIT, SAMPLE, SPLITS, load_confirm

pytestmark = pytest.mark.skipif(not Path(SAMPLE).exists(), reason="needs the frozen sample")


def test_confirm_tickets_are_fresh_and_episodes_are_stable():
    import json

    splits = json.loads(Path(SPLITS).read_text())
    used = {k for keys in splits["splits"].values() for k in keys}
    eps = load_confirm()
    assert len(eps) == 1200
    assert {e.split for e in eps} == {CONFIRM_SPLIT}
    assert all(e.episode_id.startswith(CONFIRM_SPLIT + "-") for e in eps)
    assert not {e.ticket for e in eps} & used
    assert len({e.episode_id for e in eps}) == len(eps)
    load_confirm.cache_clear()
    assert [e.to_dict() for e in load_confirm()] == [e.to_dict() for e in eps]
