"""Compare two SGLang runs request by request (P0' step 5 round trip: exported checkpoints vs originals).

  .venv/bin/python src/eval/compare_runs.py <run_a> <run_b>

Reports, over the question_ids present in both: identical output texts, identical per-request target forwards
(spec_verify_ct or completion_tokens without a drafter), identical completion_tokens; prints a JSON summary and
writes runs/<run_b>/compare_vs_<run_a>.json. Greedy + deterministic engine => both must be 100 % for the round trip.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load(run: str) -> dict[str, dict]:
    p = ROOT / "runs" / run / "outputs.jsonl"
    out = {}
    for l in p.read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            out[r["question_id"]] = r
    return out


def main() -> None:
    a_id, b_id = sys.argv[1], sys.argv[2]
    a, b = load(a_id), load(b_id)
    common = sorted(set(a) & set(b))
    same_text = [a[q]["text"] == b[q]["text"] for q in common]
    same_nfe = [a[q]["nfe"]["nfe_tgt"] == b[q]["nfe"]["nfe_tgt"] for q in common]
    same_tok = [a[q]["nfe"]["completion_tokens"] == b[q]["nfe"]["completion_tokens"] for q in common]
    same_finish = [a[q]["finish"] == b[q]["finish"] for q in common]
    res = {
        "run_a": a_id, "run_b": b_id, "n_common": len(common), "n_a": len(a), "n_b": len(b),
        "identical_text": sum(same_text), "identical_nfe": sum(same_nfe), "identical_completion_tokens": sum(same_tok), "identical_finish": sum(same_finish),
        "passed": bool(common) and all(same_text) and all(same_nfe),
        "mismatches": [{"question_id": q, "text_equal": a[q]["text"] == b[q]["text"], "nfe": [a[q]["nfe"]["nfe_tgt"], b[q]["nfe"]["nfe_tgt"]], "completion": [a[q]["nfe"]["completion_tokens"], b[q]["nfe"]["completion_tokens"]], "finish": [a[q]["finish"], b[q]["finish"]]} for q in common if not (a[q]["text"] == b[q]["text"] and a[q]["nfe"]["nfe_tgt"] == b[q]["nfe"]["nfe_tgt"])][:20],
    }
    (ROOT / "runs" / b_id / f"compare_vs_{a_id}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "mismatches"}))
    for m in res["mismatches"][:5]:
        print("  mismatch:", json.dumps(m))


if __name__ == "__main__":
    main()
