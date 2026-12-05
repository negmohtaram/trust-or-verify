import hashlib
import json
from datetime import date

import pytest

from trustrl.fetch import (
    DATA_URL,
    FIELDS,
    META_URL,
    ROW_LIMIT,
    build_query,
    check_schema,
    fetch,
    pick_days,
)


def test_pick_days_gives_one_valid_day_per_month_and_is_seeded():
    days = pick_days(20261205)
    assert [d.month for d in days] == list(range(1, 13))
    assert all(d.year == 2024 for d in days)
    assert days == pick_days(20261205)
    assert days != pick_days(1)


def test_query_selects_only_task_fields_for_one_day():
    q = build_query(date(2024, 3, 1), agencies=("DEP", "DOT"))
    assert q["$select"].split(",") == list(FIELDS)
    assert "'2024-03-01T00:00:00' and '2024-03-01T23:59:59'" in q["$where"]
    assert "agency in ('DEP', 'DOT')" in q["$where"]
    assert "resolution_description IS NOT NULL" in q["$where"]
    for private in ("incident_address", "latitude", "longitude", "location", "bbl"):
        assert private not in q["$select"]


def test_schema_check_names_missing_fields():
    meta = {"columns": [{"fieldName": f} for f in FIELDS if f != "descriptor"]}
    with pytest.raises(RuntimeError, match="descriptor"):
        check_schema(meta)
    check_schema({"columns": [{"fieldName": f} for f in FIELDS]})


def fake_get(rows_by_day, n_limit_day=None):
    def get(url, params=None):
        if url == META_URL:
            return {"columns": [{"fieldName": f} for f in FIELDS]}
        assert url == DATA_URL
        day = params["$where"].split("'")[1][:10]
        if day == n_limit_day:
            return [{"unique_key": str(i)} for i in range(ROW_LIMIT)]
        return rows_by_day.get(day, [])

    return get


def test_fetch_writes_sorted_rows_and_a_matching_manifest(tmp_path):
    days = [date(2024, 1, 5), date(2024, 2, 9)]
    rows = {
        "2024-01-05": [
            {"unique_key": "30", "agency": "DEP"},
            {"unique_key": "10", "agency": "DOT"},
        ],
        "2024-02-09": [{"unique_key": "20", "agency": "HPD"}],
    }
    raw, manifest_path = tmp_path / "raw" / "x.jsonl", tmp_path / "manifest.json"
    manifest = fetch(days, raw, manifest_path, get=fake_get(rows))

    lines = raw.read_text().splitlines()
    assert [json.loads(line)["unique_key"] for line in lines] == ["10", "20", "30"]
    assert manifest["rows"] == 3
    assert manifest["rows_per_day"] == {"2024-01-05": 2, "2024-02-09": 1}
    assert manifest["sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
    assert json.loads(manifest_path.read_text()) == manifest


def test_fetch_refuses_a_truncated_day(tmp_path):
    with pytest.raises(RuntimeError, match="row limit"):
        fetch(
            [date(2024, 1, 5)],
            tmp_path / "x.jsonl",
            tmp_path / "m.json",
            get=fake_get({}, "2024-01-05"),
        )
