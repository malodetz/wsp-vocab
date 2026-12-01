"""P55: the input gate's aggregation / summary path is pure and runs on synthetic accumulators (the P5' run and the P5b' smoke
both crashed on the final print AFTER input_gate.json was written — a KeyError on a key that summary_var never had)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.gates.input_gate import aggregate, summary_line  # noqa: E402

AFTER = 16


def _rec(n, agree0, agree_next, kl0):
    """an accumulator record: n occurrences; every j has cnt = n; agree counts as given; kl lists hold n copies of kl0 (j=0) / 0.01."""
    cnt = [n] * (AFTER + 1)
    agree = [int(round(agree0 * n))] + [int(round(agree_next * n))] * AFTER
    kl = [[kl0] * n] + [[0.01] * n] * AFTER
    return {"n": n, "cnt": cnt, "agree": agree, "kl": kl}


def test_aggregate_keep_rule_and_summary_line():
    ids = [125018, 125019, 125020]
    texts = {a: f"t{a}" for a in ids}
    # token 0 passes everything on L1 but not on E0; token 1 fails agreement; token 2 has < 3 occurrences -> input-untested
    acc = {"E0": {125018: _rec(10, 0.80, 0.95, 0.05), 125019: _rec(10, 0.95, 0.80, 0.05), 125020: _rec(2, 0.0, 0.0, 0.0)},
           "L1": {125018: _rec(10, 0.95, 0.95, 0.05), 125019: _rec(10, 0.95, 0.80, 0.05), 125020: _rec(2, 0.0, 0.0, 0.0)}}
    result, per_tok, summary_var, chosen, surviving = aggregate(acc, ids, texts, AFTER, ["E0", "L1"])
    assert chosen == "L1" and summary_var["L1"]["kept"] == 1 and summary_var["L1"]["kept_ids"] == [125018]
    assert summary_var["L1"]["fails_input"] == 1 and summary_var["L1"]["input_untested"] == 1
    assert surviving == {125018, 125020}  # kept + input-untested
    assert per_tok["125020"]["L1"]["decision"] == "input-untested" and per_tok["125019"]["L1"]["decision"] == "fails_input"
    assert np.isclose(summary_var["L1"]["overall"]["agree"][0], 20 / 22) and np.isclose(summary_var["L1"]["overall"]["kl_mean"][0], 1.0 / 22)  # pooled over kept + failed + untested
    line = summary_line(summary_var, ["E0", "L1"], chosen, surviving, 1.0)
    json.dumps(line, default=float)  # must not raise
    assert line["chosen"] == "L1" and line["surviving"] == 2 and np.isclose(line["kl0"]["L1"], 1.0 / 22)  # the line reports the POOLED KL(j=0)


def test_aggregate_no_data_variant_is_not_chosen():
    ids = [125018]
    acc = {"E0": {125018: {"n": 0, "cnt": [0] * (AFTER + 1), "agree": [0] * (AFTER + 1), "kl": [[] for _ in range(AFTER + 1)]}},
           "L1": {125018: _rec(10, 0.9, 0.9, 0.1)}}
    result, per_tok, summary_var, chosen, surviving = aggregate(acc, ids, {125018: "x"}, AFTER, ["E0", "L1"])
    assert chosen == "L1" and summary_var["E0"]["score"] is None and surviving == {125018}
