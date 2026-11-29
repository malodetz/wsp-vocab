"""Invariants of the frozen splits (SPEC §4). Run with the MLX venv:  pytest -q tests/"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = json.loads((ROOT / "data" / "splits.json").read_text())
PARTS = ["select", "dev_edit", "dev_val", "test"]


def _date_range(ids: list[str]) -> tuple[str, str]:
    dates = []
    for part in PARTS:
        for line in (ROOT / "data" / part / "problems.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["question_id"] in ids:
                dates.append(r["contest_date"][:10])
    return min(dates), max(dates)


def test_sizes_sum_to_total_and_disjoint():
    ids = [SPLITS["parts"][p]["question_ids"] for p in PARTS]
    flat = [i for x in ids for i in x]
    assert len(flat) == len(set(flat)) == SPLITS["meta"]["n_problems"] == 1055


def test_sizes_close_to_targets():
    want = {"select": 355, "dev_edit": 150, "dev_val": 150, "test": 400}
    for p in PARTS:
        assert abs(SPLITS["parts"][p]["size"] - want[p]) <= 15, (p, SPLITS["parts"][p]["size"])


def test_time_ordered_no_date_shared_between_parts():
    for a, b in zip(PARTS, PARTS[1:]):
        assert SPLITS["parts"][a]["end_date"] < SPLITS["parts"][b]["start_date"], (a, b)


def test_test_is_newest_and_select_oldest():
    assert SPLITS["parts"]["test"]["end_date"] == SPLITS["meta"]["date_range_total"][1]
    assert SPLITS["parts"]["select"]["start_date"] == SPLITS["meta"]["date_range_total"][0]


def test_files_match_splits():
    for p in PARTS:
        fids = (ROOT / "data" / p / "ids.txt").read_text().split()
        assert fids == SPLITS["parts"][p]["question_ids"]
        n_lines = sum(1 for _ in (ROOT / "data" / p / "problems.jsonl").open())
        assert n_lines == len(fids)


def test_no_private_tests_in_generation_copies():
    # the generation-side problem copies must not contain private tests (they are only needed by the evaluator)
    for p in PARTS:
        first = json.loads((ROOT / "data" / p / "problems.jsonl").read_text().splitlines()[0])
        assert "private_test_cases" not in first
