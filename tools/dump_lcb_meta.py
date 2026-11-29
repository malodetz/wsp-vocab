"""Regenerate data/lcb_raw/release_v6_meta.jsonl (input of src/eval/make_splits.py) on a fresh machine.

Run inside .venv_lcb from the repo root (LCB's prompt loader expects CWD = the LCB checkout):
    cd data/lcb_raw/LiveCodeBench && ../../../.venv_lcb/bin/python ../../../tools/dump_lcb_meta.py
then:
    python src/eval/make_splits.py && python -m pytest -q tests/test_splits.py

The dump drops private_test_cases (v1: a full dump is 9.4 GB, the metadata copy ~2.2 MB). The committed
data/splits.json and data/*/ids.txt are the frozen v1 splits; make_splits must reproduce the same question ids
(compare with `git diff data/*/ids.txt`; only input_meta_sha256 in splits.json may change if field order differs).
"""
from __future__ import annotations

import json
from pathlib import Path

from lcb_runner.benchmarks.code_generation import load_code_generation_dataset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "lcb_raw" / "release_v6_meta.jsonl"
DROP = {"private_test_cases"}


def main() -> None:
    rows = load_code_generation_dataset("release_v6")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for p in rows:
            d = {k: v for k, v in vars(p).items() if k not in DROP}
            for k, v in list(d.items()):
                if hasattr(v, "isoformat"):
                    d[k] = v.isoformat()
                elif hasattr(v, "value"):  # enums (platform, difficulty)
                    d[k] = v.value
                elif isinstance(v, list) and v and hasattr(v[0], "__dict__"):
                    d[k] = [{kk: (vv.value if hasattr(vv, "value") else vv) for kk, vv in vars(x).items()} for x in v]
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} problems to {OUT}")


if __name__ == "__main__":
    main()
