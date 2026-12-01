"""P5b' D37: oracle replay arithmetic on a synthetic trace (run boundaries through cap-hit rounds, merged lengths by start
position, a span straddling a run end, the B=1 case = token saving)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.gates.oracle_rounds import (merged_lengths, occ_single, prepare, replay, run_bounds, spans_in_doc,  # noqa: E402
                                     seq_keys)


def _doc(gen, rounds, rej, qid="q"):
    return {"qid": qid, "gen": np.asarray(gen, dtype=np.int64), "rounds": rounds, "rejection": rej, "finish": "eos", "spec_verify_ct": len(rounds)}


def test_run_bounds_span_cap_hit_rounds():
    d = _doc(list(range(11)), [4, 4, 2, 1], [False, False, True, True])
    b, lo = run_bounds(d)
    assert b.tolist() == [10, 11] and lo.tolist() == [10, 1]  # the two cap-hit rounds + the rejecting round form ONE run of 10


def test_merged_lengths_and_straddle():
    gen = [1, 2, 3, 1, 2, 3, 4, 5, 1, 2, 9]      # (1,2) at 0, 3, 8 -> 3 merges -> 8 merged tokens
    d = _doc(gen, [4, 4, 2, 1], [False, False, True, True])
    st = prepare([d])[0]
    seqs = {125018: (1, 2)}
    sp = spans_in_doc(st["gen"], seq_keys(seqs))
    assert sp == [(0, 2, 125018), (3, 2, 125018), (8, 2, 125018)]
    s_, k_ = np.asarray([x[0] for x in sp]), np.asarray([x[1] for x in sp])
    assert merged_lengths(s_, k_, st["bounds"], st["n"]).tolist() == [7, 1]
    rep = replay([st], {"q": (s_, k_)}, [4, 2, 1])
    assert rep["base"][4] == 4 == rep["rounds_observed"] and rep["merged"][4] == 3   # 10 -> 7 crosses a multiple of 4: one round saved
    assert rep["base"][2] == 6 and rep["merged"][2] == 5 and rep["base"][1] == 11 and rep["merged"][1] == 8  # 1/6 at B = 2; 3/11 at B = 1
    # one merge only (at 0): the run 10 -> 9 crosses no multiple of 4 nor of 2 -> no round saved at B = 4 or 2
    s1, k1 = np.asarray([0]), np.asarray([2])
    assert merged_lengths(s1, k1, st["bounds"], st["n"]).tolist() == [9, 1]
    rep1 = replay([st], {"q": (s1, k1)}, [4, 2])
    assert rep1["merged"][4] == 4 and rep1["merged"][2] == 6
    # a span straddling the run end at 10 belongs to the run of its first constituent: (2,9) at 9
    sp2 = spans_in_doc(st["gen"], seq_keys({125019: (2, 9)}))
    assert sp2 == [(9, 2, 125019)]
    assert merged_lengths(np.asarray([9]), np.asarray([2]), st["bounds"], st["n"]).tolist() == [10, 0]
    # explicit merged sequence [1,2,3,1,2,3,4,5,1,A]: 10 tokens, the last one straddles the boundary -> run 1 keeps 10, run 2 has 0


def test_occ_single_self_overlap():
    g = np.asarray([5, 5, 5, 5, 6, 5, 5], dtype=np.int64)
    assert occ_single(g, (5, 5)).tolist() == [0, 2, 5]  # left-to-right, non-overlapping
    assert occ_single(g, (5, 5, 5)).tolist() == [0]
    assert occ_single(g, (6, 5)).tolist() == [4]


def test_longest_match_prefers_k3():
    gen = [1, 2, 3, 1, 2, 3, 7]
    seqs = {125018: (1, 2), 125019: (1, 2, 3)}
    sp = spans_in_doc(np.asarray(gen), seq_keys(seqs))
    assert sp == [(0, 3, 125019), (3, 3, 125019)]


def test_trace_roundtrip(tmp_path):
    rows = [{"question_id": "q", "rid": "r", "finish": "eos", "completion_tokens": 4, "spec_verify_ct": 2, "rounds": [3, 1], "sched_acc_len": [3, 1],
             "sched_correct_drafts": [2, 0], "sched_verify_len": [4, 4], "sched_cap_trim": [0, 0], "gen_ids": [1, 2, 3, 4]}]
    p = tmp_path / "rounds.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    from src.gates.oracle_rounds import load_trace
    docs = load_trace(p)
    assert docs[0]["rejection"] == [True, True] and run_bounds(docs[0])[1].tolist() == [3, 1]
