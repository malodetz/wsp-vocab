"""P5b' D36: the round-trace post-processing on a synthetic SSE stream (cumulative output_ids per event, one event per verify
round, EOS committed but absent from output_ids, a scheduler record, one request that diverges from the corpus)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval.round_trace import T3_EOS_ID, analyze  # noqa: E402


def _write_run(d: Path):
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({"run_id": "syn", "smoke": 0, "server_info": {"speculative_algorithm": "DSPARK"}}))
    # request A: 17 text ids + EOS committed in a final EOS-only round; rounds 10, 7, 1 (the last event carries no new ids)
    ids_a = list(range(1000, 1017))
    rounds_a = [10, 7, 1]
    # request B: rounds 9, 9 (length finish, no EOS)
    ids_b = list(range(2000, 2018))
    rounds_b = [9, 9]
    events = []
    for rid, ids, rounds, fin in (("ridA", ids_a, rounds_a, "stop"), ("ridB", ids_b, rounds_b, "length")):
        cum = []
        for i, c in enumerate(rounds):
            last = i == len(rounds) - 1
            take = [] if (fin == "stop" and last) else ids[len(cum): len(cum) + c]  # the EOS-only round returns no ids
            cum = cum + take
            mi = {"id": rid, "index": 0 if rid == "ridA" else 1, "completion_tokens": len(cum)}
            if last:
                mi["finish_reason"] = {"type": fin, "matched": None}
                mi["spec_verify_ct"] = len(rounds)
                mi["completion_tokens"] = len(cum) + (1 if fin == "stop" else 0)
            events.append({"text": "", "output_ids": cum, "meta_info": mi})
    with (d / "stream_events.jsonl").open("w") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")
    with (d / "raw_responses.jsonl").open("w") as f:
        f.write(json.dumps({"question_id": "qA", "prompt_token_ids": [1, 2], "rid": "ridA", "response": {"text": "", "output_ids": ids_a, "meta_info": {"id": "ridA", "completion_tokens": 18, "spec_verify_ct": 3, "finish_reason": {"type": "stop"}}}}) + "\n")
        f.write(json.dumps({"question_id": "qB", "prompt_token_ids": [1, 3], "rid": "ridB", "response": {"text": "", "output_ids": ids_b, "meta_info": {"id": "ridB", "completion_tokens": 18, "spec_verify_ct": 2, "finish_reason": {"type": "length"}}}}) + "\n")
    (d / "rids.json").write_text(json.dumps({"ridA": "qA", "ridB": "qB"}))
    recs = []
    fc = 0
    for rid, rounds in (("ridA", rounds_a), ("ridB", rounds_b)):
        pref = 0
        for c in rounds:
            fc += 1
            recs.append({"forward_ct": fc, "bs": 1, "reqs": [{"rid": rid, "prefix_len": pref, "verify_len": 10, "acc_len": c, "correct_drafts": c - 1, "cap_trim": 0, "bonus_token": 5}]})
            pref += c
    (d / "dspark_info_record.json").write_text(json.dumps({"records": [{"mode": "static", "gamma": 9, "verify_num_draft_tokens": 10, "components": ["reqs"], "records": recs}]}))
    corpus = {"qA": {"gen": ids_a + [T3_EOS_ID], "spec_verify_ct": 3, "completion_tokens": 18, "finish": "eos"},
              "qB": {"gen": ids_b[:5] + [7] + ids_b[6:], "spec_verify_ct": 2, "completion_tokens": 18, "finish": "length"}}  # B diverges at position 5
    return corpus


def test_analyze_synthetic(tmp_path):
    d = tmp_path / "syn"
    corpus = _write_run(d)
    s = analyze("syn", rdir=d, corpus_rows=corpus)
    v = s["validation"]
    assert v["rounds_eq_spec_verify_ct"] == 2 and v["sum_eq_completion_tokens"] == 2 and v["eos_missing_in_output_ids"] == 1
    assert v["sched_records_available"] == 2 and v["sched_round_records_eq_verify_ct"] == 2 and v["sched_prefix_consistent"] == 2 and v["stream_rounds_eq_sched"] == 2 and v["sched_post_stop_records_total"] == 0
    assert s["corpus_comparison"]["identical"] == 1 and s["corpus_comparison"]["mismatch_qids"] == ["qB"] and s["corpus_comparison"]["first_divergence_quantiles_10_25_50_75_90"] == [5, 5, 5, 5, 5]
    assert s["accepted_length_histogram"] == {"1": 1, "7": 1, "9": 2, "10": 1} and s["block_max_observed"] == 10
    assert s["totals"]["rounds"] == 5 and s["totals"]["committed_tokens"] == 36 and abs(s["totals"]["tau_pooled"] - 7.2) < 1e-9
    assert s["cap_hit_share"] == 0.2 and s["rejection_share"] == 0.8   # by the observed block max (10)
    assert s["scheduler_record"]["cap_hits_all_drafts_accepted"] == 1 and s["scheduler_record"]["rejections"] == 4   # verify_len 10: a 9-token round rejected one draft
    rows = [json.loads(l) for l in (d / "rounds.jsonl").read_text().splitlines()]
    assert rows[0]["rounds"] == [10, 7, 1] and rows[1]["rounds"] == [9, 9] and rows[0]["gen_ids"][-1] == T3_EOS_ID and rows[0]["eos_appended"]  # the EOS-only final round


def test_analyze_delta_records(tmp_path):
    import json as _json
    d = tmp_path / "syn2"
    _write_run(d)
    # rewrite the events in the delta format that run() writes (n_new / new_ids), dropping the empty EOS-only event's ids
    evs = [_json.loads(l) for l in (d / "stream_events.jsonl").read_text().splitlines()]
    out, last = [], {}
    for e in evs:
        rid = e["meta_info"]["id"]; ids = e["output_ids"]; prev = last.get(rid, 0)
        out.append({"id": rid, "index": e["meta_info"]["index"], "n_new": len(ids) - prev, "new_ids": ids[prev:], "completion_tokens": e["meta_info"]["completion_tokens"], "spec_verify_ct": e["meta_info"].get("spec_verify_ct"), "finish_reason": e["meta_info"].get("finish_reason")})
        last[rid] = len(ids)
    (d / "stream_events.jsonl").write_text("".join(_json.dumps(o) + "\n" for o in out))
    s = analyze("syn2", rdir=d, corpus_rows={})
    assert s["validation"]["rounds_eq_spec_verify_ct"] == 2 and s["validation"]["sum_eq_completion_tokens"] == 2 and s["accepted_length_histogram"] == {"1": 1, "7": 1, "9": 2, "10": 1}
