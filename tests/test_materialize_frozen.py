import json

import pytest

from src.eval.make_splits import PARTS, materialize_frozen


def test_materialize_frozen_validates_all_parts_before_writing(tmp_path):
    rows = [{"question_id": str(i), "contest_date": f"2025-01-0{i + 1}"} for i in range(4)]
    parts = {}
    for part, row in zip(PARTS, rows):
        directory = tmp_path / part
        directory.mkdir()
        (directory / "ids.txt").write_text(row["question_id"] + "\n")
        parts[part] = {"question_ids": [row["question_id"]], "start_date": row["contest_date"], "end_date": row["contest_date"]}
    manifest = tmp_path / "splits.json"
    frozen = json.dumps({"parts": parts})
    manifest.write_text(frozen)
    with pytest.raises(ValueError, match="private test cases"):
        materialize_frozen([*rows[:-1], {**rows[-1], "private_test_cases": []}], tmp_path)
    assert not list(tmp_path.glob("*/problems.jsonl"))
    with pytest.raises(ValueError, match="IDs do not match"):
        materialize_frozen([*rows[:-1], rows[0]], tmp_path)
    materialize_frozen(list(reversed(rows)), tmp_path)
    assert manifest.read_text() == frozen
    for part, row in zip(PARTS, rows):
        assert json.loads((tmp_path / part / "problems.jsonl").read_text()) == row
