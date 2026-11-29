"""E0.3 — freeze the data splits of SPEC §4 on LiveCodeBench release_v6.

Order: (contest_date, question_id). Boundaries are placed at whole contest dates so that the
stock evaluator's --start_date/--end_date filters (inclusive on contest_date) reproduce each
part exactly (see docs/v1/REPORT_v1.md U18). Target sizes for 1055 problems: SELECT 355, DEV-EDIT 150,
DEV-VAL 150, TEST 400; actual sizes may differ by at most one contest date's problems.

Run (any venv with stdlib only):  python src/eval/make_splits.py
Input : data/lcb_raw/release_v6_meta.jsonl (gitignored; produced in .venv_lcb by dumping
        load_code_generation_dataset("release_v6") without private_test_cases)
Output: data/splits.json, data/<part>/problems.jsonl, data/<part>/ids.txt
"""
from __future__ import annotations

import collections
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
META = ROOT / "data" / "lcb_raw" / "release_v6_meta.jsonl"
PARTS = ["select", "dev_edit", "dev_val", "test"]
TARGETS = [355, 505, 655]  # cumulative boundaries after select, dev_edit, dev_val
LCB_COMMIT = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
HF_DATASET = "livecodebench/code_generation_lite"
HF_DATASET_SHA = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"


def load_rows() -> list[dict]:
    rows = [json.loads(l) for l in META.read_text().splitlines() if l.strip()]
    rows.sort(key=lambda r: (r["contest_date"], r["question_id"]))
    return rows


def choose_boundary(rows: list[dict], cum_target: int) -> int:
    """Return the index of the first row of the next part, aligned to a change of contest_date.

    Candidates: the index of the first row whose date differs from the date of the row just
    before the target (so the date of rows[target-1] is not split), and the equivalent for
    rows[target]. Pick the candidate closest to the target.
    """
    def first_index_with_date_change(idx: int) -> int:
        # smallest i such that rows[i].date != rows[i-1].date, searching outward from idx
        d = rows[idx]["contest_date"][:10]
        i = idx
        while i > 0 and rows[i - 1]["contest_date"][:10] == d:
            i -= 1
        return i

    cands = {first_index_with_date_change(cum_target), first_index_with_date_change(cum_target - 1)}
    return min(cands, key=lambda i: (abs(i - cum_target), i))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--materialize-frozen", action="store_true", help="rebuild ignored problem files without rewriting frozen split manifests")
    args = parser.parse_args()
    rows = load_rows()
    if args.materialize_frozen:
        materialize_frozen(rows, ROOT / "data")
        return
    assert len(rows) == 1055, len(rows)
    assert len({r["question_id"] for r in rows}) == 1055
    bounds = [0] + [choose_boundary(rows, t) for t in TARGETS] + [len(rows)]
    splits = {"meta": {
        "source": "LiveCodeBench code_generation, release_v6",
        "hf_dataset": HF_DATASET, "hf_dataset_sha": HF_DATASET_SHA, "lcb_git_commit": LCB_COMMIT,
        "input_meta_sha256": hashlib.sha256(META.read_bytes()).hexdigest(),
        "n_problems": len(rows), "ordering": "(contest_date, question_id)",
        "rule": "split by time at whole contest dates; stock --start_date/--end_date (inclusive) reproduce each part",
        "date_range_total": [rows[0]["contest_date"][:10], rows[-1]["contest_date"][:10]],
        "python": sys.version.split()[0],
    }, "parts": {}}
    all_ids: list[str] = []
    for part, a, b in zip(PARTS, bounds[:-1], bounds[1:]):
        sub = rows[a:b]
        ddir = ROOT / "data" / part
        ddir.mkdir(parents=True, exist_ok=True)
        with (ddir / "problems.jsonl").open("w") as f:
            for r in sub:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        (ddir / "ids.txt").write_text("\n".join(r["question_id"] for r in sub) + "\n")
        dates = [r["contest_date"][:10] for r in sub]
        splits["parts"][part] = {
            "size": len(sub), "start_date": min(dates), "end_date": max(dates),
            "platform": dict(collections.Counter(r["platform"] for r in sub)),
            "difficulty": dict(collections.Counter(r["difficulty"] for r in sub)),
            "n_starter_code": sum(1 for r in sub if r["starter_code"]),
            "question_ids": [r["question_id"] for r in sub],
        }
        all_ids += [r["question_id"] for r in sub]
        print(f"{part:9s} n={len(sub):4d}  {min(dates)} .. {max(dates)}  "
              f"{dict(collections.Counter(r['platform'] for r in sub))} {dict(collections.Counter(r['difficulty'] for r in sub))}")
    assert len(all_ids) == len(set(all_ids)) == 1055
    (ROOT / "data" / "splits.json").write_text(json.dumps(splits, indent=1, ensure_ascii=False))
    print("boundaries (cumulative):", bounds, "targets:", TARGETS)
    print("written data/splits.json")


def materialize_frozen(rows: list[dict], data_dir: Path) -> None:
    """Validate coverage and dates against the committed split before writing any problems."""
    splits = json.loads((data_dir / "splits.json").read_text())["parts"]
    by_id = {row["question_id"]: row for row in rows}
    all_ids = [qid for part in PARTS for qid in splits[part]["question_ids"]]
    if len(by_id) != len(rows) or len(all_ids) != len(set(all_ids)) or set(by_id) != set(all_ids):
        raise ValueError("metadata IDs do not match the frozen splits")
    outputs = {}
    for part in PARTS:
        split = splits[part]
        ids = split["question_ids"]
        if (data_dir / part / "ids.txt").read_text().split() != ids:
            raise ValueError(f"{part}: ids.txt does not match splits.json")
        selected = [by_id[qid] for qid in ids]
        dates = [row["contest_date"][:10] for row in selected]
        if min(dates) != split["start_date"] or max(dates) != split["end_date"]:
            raise ValueError(f"{part}: metadata date range does not match frozen split")
        if any("private_test_cases" in row for row in selected):
            raise ValueError("generation metadata must not contain private test cases")
        outputs[part] = selected
    for part, selected in outputs.items():
        path = data_dir / part / "problems.jsonl"
        with path.open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in selected)
        print(f"{part}: materialized {len(selected)} problems; split unchanged")


if __name__ == "__main__":
    main()
