"""P67 (P8' Step 0): the D15 budget driver (src/eval/budget.py) without a server — shapes of the server calls, the merged
response of a forced request, the ids-based cross-check, and the post-processing of a budget run."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval.budget import CLOSE_TEXT, budget_cross_check, is_forced, merge_forced, run_budget  # noqa: E402


class FakeTok:
    """Enough of a tokenizer for the driver and for postprocess(): ids = byte values of utf-8, one token per byte."""

    def encode(self, text, add_special_tokens=False):
        return [b for b in text.encode("utf-8")]

    def decode(self, ids, skip_special_tokens=False):
        return bytes(ids).decode("utf-8", errors="replace")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        b = text.encode("utf-8")
        return {"input_ids": list(b), "offset_mapping": [(0, 0)] * len(b)}


def resp(text, finish, ids, verify, prompt_tokens=10, hist=None):
    n = len(ids)
    return {"text": text, "output_ids": list(ids), "meta_info": {"id": "x", "prompt_tokens": prompt_tokens, "completion_tokens": n, "finish_reason": {"type": finish}, "spec_verify_ct": verify,
            "num_retractions": 0, "e2e_latency": 1.0, "spec_accept_rate": 0.4, "spec_num_correct_drafts": n - verify, "spec_num_proposed_drafts": 9 * verify,
            "spec_correct_drafts_histogram": hist if hist is not None else [verify - 1, 1] + [0] * 8}}


class FakeServer:
    """Phase 1: requests whose question_id is in `forced` stop at the cap without '</think>'; everything else finishes with the tag.
    Batched calls get a list of prompts and must answer with a list in order."""

    def __init__(self, forced):
        self.forced = set(forced); self.calls = []

    def __call__(self, payload):
        self.calls.append(json.loads(json.dumps(payload)))
        many = isinstance(payload["input_ids"][0], list)
        prompts = payload["input_ids"] if many else [payload["input_ids"]]
        sps = payload["sampling_params"] if isinstance(payload["sampling_params"], list) else [payload["sampling_params"]]
        out = []
        for p, sp in zip(prompts, sps):
            tag = bytes(p).decode()
            qid = tag.split(":")[0]
            if len(tag) > 40:  # a continuation prompt (prompt + phase-1 text + closing tag): the answer after '</think>'
                assert CLOSE_TEXT in tag and sp["max_new_tokens"] == 4096
                out.append(resp("```python\nprint(1)\n```", "stop", range(300, 303), 1, prompt_tokens=len(p)))
            elif qid in self.forced:
                assert sp["max_new_tokens"] == 8192
                out.append(resp("thinking" * 5, "length", range(100, 105), 2))
            else:
                out.append(resp("reasoning</think>```python\nprint(0)\n```", "stop", range(200, 203), 1))
        return out if many else out[0]


def prompts(k):
    return [{"question_id": f"q{i}", "prompt_token_ids": list(f"q{i}:".encode())} for i in range(k)]


def test_is_forced():
    assert is_forced("abc", "length") and not is_forced("abc</think>", "length") and not is_forced("abc", "stop")


def test_merge_forced_keeps_ids_and_sums_phases():
    r1 = resp("think", "length", [1, 2, 3, 4, 5], 2); r2 = resp("ans", "stop", [7, 8, 9], 1)
    r = merge_forced(r1, r2, n_close=4)
    assert r["text"] == "think" + CLOSE_TEXT + "ans" and r["output_ids"] == [1, 2, 3, 4, 5, 7, 8, 9]
    mi = r["meta_info"]
    assert mi["completion_tokens"] == 8 and mi["spec_verify_ct"] == 3 and mi["prompt_tokens"] == 10 and mi["finish_reason"]["type"] == "stop"
    assert mi["num_retractions"] == 0 and mi["spec_num_correct_drafts"] == (3 + 2) and mi["spec_num_proposed_drafts"] == 27
    p1, p2 = mi["_phases"]
    assert p1["phase"] == "think" and p1["verify_hist_ok"] and p2["phase"] == "continuation" and p2["continuation_prefill_forwards"] == 1 and p2["injected_close_tokens"] == 4
    assert p2["continuation_prefill_tokens"] == 10


def test_run_budget_batched_calls_and_order():
    srv = FakeServer(forced={"q0", "q3"})
    res = run_budget(prompts(5), srv, FakeTok().encode, budget=8192, cont_tokens=4096, sp={"temperature": 0.0}, chunk=2, mode="batched")
    p1 = [c for c in srv.calls if isinstance(c["sampling_params"], list) and c["sampling_params"][0]["max_new_tokens"] == 8192]
    p2 = [c for c in srv.calls if isinstance(c["sampling_params"], list) and c["sampling_params"][0]["max_new_tokens"] == 4096]
    assert [len(c["input_ids"]) for c in p1] == [2, 2, 1] and [len(c["input_ids"]) for c in p2] == [1, 1]
    assert all(isinstance(c["input_ids"][0], list) for c in srv.calls) and len(srv.calls) == 5
    assert res["n_forced"] == 2 and res["stats"]["requests_phase2"] == 2 and res["stats"]["calls_phase2"] == 2
    assert [p["question_id"] for p, _, _ in res["recs"]] == [f"q{i}" for i in range(5)]
    forced_rows = [r for _, r, _ in res["recs"] if len(r["meta_info"]["_phases"]) == 2]
    assert len(forced_rows) == 2 and all("output_ids" in r for r in forced_rows)
    cont_prompt = p2[0]["input_ids"][0]
    assert bytes(cont_prompt).decode() == "q0:" + "thinking" * 5 + CLOSE_TEXT  # D15: the re-encoded phase-1 text + the closing tag
    assert all("output_ids" in r for _, r, _ in res["recs"])  # unforced responses pass through with their ids


def test_run_budget_serial_matches_the_old_call_pattern():
    srv = FakeServer(forced={"q1"})
    res = run_budget(prompts(3), srv, FakeTok().encode, budget=8192, cont_tokens=4096, sp={"temperature": 0.0}, chunk=32, mode="serial")
    assert all(not isinstance(c["input_ids"][0], list) and isinstance(c["sampling_params"], dict) for c in srv.calls)
    assert [c["sampling_params"]["max_new_tokens"] for c in srv.calls] == [8192, 8192, 4096, 8192]
    assert res["n_forced"] == 1 and res["stats"]["calls_phase1"] == 3 and res["stats"]["calls_phase2"] == 1
    assert [r["meta_info"]["completion_tokens"] for _, r, _ in res["recs"]] == [3, 8, 3]
    assert res["recs"][1][1]["output_ids"] == [100, 101, 102, 103, 104, 300, 301, 302]
    with pytest.raises(AssertionError):
        run_budget(prompts(2), srv, FakeTok().encode, budget=8192, cont_tokens=4096, sp={}, chunk=32, mode="whatever")


def test_budget_cross_check_ids_and_hist():
    forced = {"out_tokens": 8, "gen_ids": list(range(8)), "nfe": {"phases": [{"finish": "length", "spec_verify_ct": 2, "completion_tokens": 5, "verify_hist_ok": True},
                                                                           {"finish": "stop", "spec_verify_ct": 1, "completion_tokens": 3, "verify_hist_ok": True}]}}
    x = budget_cross_check(forced)
    assert x["ids_ok"] and x["hist_ok"] and x["eos_phases"] == 1 and x["completion_minus_gen_ids"] == 0
    cut = {"out_tokens": 3, "gen_ids": [1, 2], "nfe": {"phases": [{"finish": "stop", "spec_verify_ct": 1, "completion_tokens": 3, "verify_hist_ok": True}]}}
    assert budget_cross_check(cut)["ids_ok"]  # + 1 at EOS
    old = {"out_tokens": 8, "gen_ids": None, "nfe": {"phases": []}}  # the P7' driver: no ids for a forced row
    assert not budget_cross_check(old)["ids_ok"]
    bad_hist = {"out_tokens": 5, "gen_ids": list(range(5)), "nfe": {"phases": [{"finish": "length", "spec_verify_ct": 2, "completion_tokens": 5, "verify_hist_ok": False}]}}
    x = budget_cross_check(bad_hist)
    assert x["ids_ok"] and not x["hist_ok"]


def _postprocess(recs, rdir):
    from argparse import Namespace

    from src.eval.sglang_run import postprocess
    args = Namespace(patch=None, part="dev_edit", sanity_20=False, m0_run=None, output_gate=None, budget=8192, server_log=None, corpus=None, postprocess_only=False)
    cfg = {"nfe_method": "test", "batch": "test", "patch": None}
    return postprocess(recs, args, rdir, cfg, FakeTok(), None, None, 1.0, lambda *_: None, spec_alg="DSPARK")


def test_postprocess_of_a_budget_run_passes_the_cross_check(tmp_path):
    srv = FakeServer(forced={"q0"})
    res = run_budget(prompts(3), srv, FakeTok().encode, budget=8192, cont_tokens=4096, sp={"temperature": 0.0}, chunk=32, mode="batched")
    (tmp_path / "raw_responses.jsonl").write_text("")
    _postprocess(res["recs"], tmp_path)
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert m["nfe"]["cross_check_ok"] is True and m["nfe"]["cross_check_budget"]["ids_ok_all"] and m["nfe"]["cross_check_budget"]["n_forced_rows"] == 1
    assert m["forced_continuations"] == 1 and m["nfe"]["target_forwards_total"] == (2 + 1) + 1 + 1  # q0: phases 2 + 1; q1, q2: 1 each
    rows = [json.loads(l) for l in (tmp_path / "outputs.jsonl").read_text().splitlines()]
    assert all(r["gen_ids"] is not None for r in rows) and len(rows[0]["gen_ids"]) == 8 and rows[0]["has_think_end"]
    assert rows[0]["code"].strip() == "print(1)" and rows[0]["truncated"] is False and rows[0]["nfe"]["phases"][1]["continuation_prefill_forwards"] == 1
