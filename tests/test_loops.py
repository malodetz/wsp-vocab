"""P7' D42: the loop detector on synthetic texts (sliding 1,024-token window, 8-gram repetition share > 0.5, onset, labels)."""
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval.loops import N, WINDOW, analyse_ids, loop_period, ngram_repetition_profile, summarize, unit_kind  # noqa: E402


def _brute(ids, i, w=WINDOW, n=N):
    win = ids[i : i + w]
    c = Counter(hash(tuple(win[p : p + n])) for p in range(w - n + 1))
    return sum(v for v in c.values() if v >= 2) / (w - n + 1)


def _rng(seed):
    import random
    return random.Random(seed)


def test_rolling_equals_brute_force():
    r = _rng(1)
    vocab = 40
    ids = [r.randrange(vocab) for _ in range(300)]
    ids += [7] * 50  # a degenerate stretch
    ids += [r.randrange(vocab) for _ in range(200)]
    for w, n in ((64, 8), (33, 8), (64, 3)):
        rep = ngram_repetition_profile(ids, w, n)
        assert len(rep) == len(ids) - w + 1
        for i in range(len(rep)):
            assert abs(rep[i] - _brute(ids, i, w, n)) < 1e-12, (w, n, i)


def test_clean_random_text_has_zero_repetition():
    r = _rng(2)
    ids = [r.randrange(5_000) for _ in range(3_000)]
    assert max(ngram_repetition_profile(ids)) == 0.0
    a = analyse_ids(ids)
    assert a["label"] == "clean" and a["onset"] is None and a["loop_share"] == 0.0


def test_pure_loop_from_start_onset_zero():
    unit = list(range(100, 120))  # 20-token unit
    ids = (unit * 200)[:4_000]
    a = analyse_ids(ids)
    assert a["onset"] == 0 and a["label"] == "loop" and a["loop_share"] == 1.0 and a["max_rep"] > 0.99
    assert loop_period(ids, 0) == 20 and unit_kind(20) == "line"


def test_onset_is_first_window_start_not_the_first_repeated_token():
    # 2,000 clean tokens, then a 30-token loop for the rest. The first looping window is the one that contains >= 50 %
    # covered positions: it starts BEFORE the loop begins (clean tokens lie in its first half).
    r = _rng(3)
    clean = [r.randrange(10_000, 60_000) for _ in range(2_000)]
    unit = list(range(100, 130))
    loop = (unit * 200)[: 2_500]
    ids = clean + loop
    a = analyse_ids(ids)
    assert a["label"] == "loop"
    # the onset window must satisfy the rule, and the window before it must not
    rep = ngram_repetition_profile(ids)
    assert rep[a["onset"]] > 0.5 and (a["onset"] == 0 or rep[a["onset"] - 1] <= 0.5)
    assert 2_000 - WINDOW < a["onset"] < 2_000  # starts in the clean part, ends after the loop started
    assert abs(a["loop_share"] - (len(ids) - a["onset"]) / len(ids)) < 1e-12
    assert loop_period(ids, a["onset"]) == 30


def test_short_loop_is_borderline_not_loop():
    r = _rng(4)
    clean = [r.randrange(10_000, 60_000) for _ in range(6_000)]
    unit = list(range(100, 130))
    ids = clean + (unit * 100)[:900]  # < 25 % of the answer
    a = analyse_ids(ids)
    assert a["label"] == "borderline" and 0 < a["loop_share"] < 0.25


def test_eos_excluded_and_short_answer():
    ids = [1] * 50
    a = analyse_ids(ids + [124_900])
    assert a["n_gen"] == 50 and a["n_windows"] == 0 and a["label"] == "clean"
    assert analyse_ids([])["label"] == "clean"


def test_summary_and_kinds():
    per = [{"n_gen": 100, "loop_share": 0.9, "label": "loop", "onset": 10, "period": 5},
           {"n_gen": 100, "loop_share": 0.0, "label": "clean", "onset": None, "period": None}]
    s = summarize(per)
    assert s["n_loop"] == 1 and s["loop_token_share"] == pytest.approx(0.45) and s["onset_median"] == 10 and s["onset_p90"] == 10
    assert s["loop_unit_kinds"] == {"phrase": 1}
    assert unit_kind(1) == "token-pair" and unit_kind(60) == "line" and unit_kind(500) == "step/paragraph" and unit_kind(5000) == "block"


def test_max_rep_of_looper_above_threshold():
    r = _rng(5)
    clean = [r.randrange(10_000, 60_000) for _ in range(1_500)]
    ids = clean + [3] * 3_000
    a = analyse_ids(ids)
    assert a["max_rep"] > 0.5 and a["rep_end"] > 0.99


def test_auc_numpy_matches_definition():
    from src.eval.loops import analyse_ids as _a  # noqa: F401
    from src.gates.loop_directions import auc
    import numpy as np
    assert auc(np.array([1.0, 2.0, 3.0, 4.0]), np.array([0, 0, 1, 1])) == 1.0
    assert auc(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1, 1, 0, 0])) == 0.0
    assert auc(np.array([1.0, 1.0, 1.0, 1.0]), np.array([1, 0, 1, 0])) == 0.5  # all ties
    assert auc(np.array([1.0, 2.0, 2.0, 3.0]), np.array([0, 1, 0, 1])) == pytest.approx(0.875)  # (1 win, 1 tie = 0.5, 2 wins) / 4 pairs
