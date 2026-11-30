"""Free-running false-emission classification on synthetic data (CPU)."""
import sys
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.tok.patch import TokenPatch  # noqa: E402
from src.eval import emissions as EM  # noqa: E402

V = 248320


class FakeHF:
    """decodes ids: old ids -> 'a'+str(id); new ids via patch.expand"""
    def __init__(self, patch): self.patch = patch
    def decode(self, ids, skip_special_tokens=False):
        return "".join(("w" if t == 1 else "x" if t == 2 else "y" if t == 3 else f"<{t}>") for t in self.patch.expand(list(ids)))


@pytest.fixture
def patch(): return TokenPatch({V: [1, 2], V + 1: [2, 3]}, vocab_size=V)  # V -> 'wx', V+1 -> 'xy'


def test_spans_and_classes(patch):
    hf = FakeHF(patch)
    gen = [3, V, 2, V + 1]            # decodes to 'y' 'wx' 'x' 'xy'  -> "ywxxxy"
    spans, em = EM.spans_from_gen_ids(gen, patch, hf)
    assert hf.decode(gen) == "ywxxxy" and spans == [(0, 1), (1, 3), (3, 4), (4, 6)]
    assert [e["tok_index"] for e in em] == [1, 3] and em[0]["start"] == 1 and em[1]["start"] == 4
    # M0 wrote 'ywxz' -> first emission correct ('wx' at 1..3), divergence at 3 (arm 'x' vs M0 'z'), second after
    em = EM.classify(em, "ywxz", EM.first_divergence("ywxxxy", "ywxz"))
    assert [e["cls"] for e in em] == ["correct", "after"]
    # M0 wrote 'yz...' -> the arm's first emission is spurious (divergence exactly at its start: M0 does not write 'wx' here)
    em2 = EM.classify(EM.spans_from_gen_ids(gen, patch, hf)[1], "yz", EM.first_divergence("ywxxxy", "yz"))
    assert [e["cls"] for e in em2] == ["spurious", "after"]
    # M0 shares a prefix with the sequence (' = int(next' vs ' = int(input' pattern): still spurious
    em3 = EM.classify(EM.spans_from_gen_ids(gen, patch, hf)[1], "ywq", EM.first_divergence("ywxxxy", "ywq"))
    assert em3[0]["cls"] == "spurious"


def test_summarize_rates(patch):
    hf = FakeHF(patch)
    gen = [3, V, 2, V + 1]
    def pa(m0):
        em = EM.classify(EM.spans_from_gen_ids(gen, patch, hf)[1], m0, EM.first_divergence("ywxxxy", m0))
        return {"broken": True, "passes": False, "emissions": em}
    per, tot = EM.summarize([pa("ywxz"), pa("yz")], patch, {V: "wx", V + 1: "xy"})
    assert tot["correct"] == 1 and tot["spurious"] == 1 and tot["after"] == 2 and tot["false_emission_rate"] == 0.25
    assert per[V]["emissions"] == 2 and per[V]["false_emission_rate"] == 0.5 and per[V]["correct_broken"] == 1


def test_text_reconstruction_mode(patch):
    hf = FakeHF(patch)
    # text reconstruction only sees occurrences of the exact old-ID sequence; disabled tokens are skipped
    p2 = TokenPatch({V: [1, 2], V + 1: [2, 3]}, vocab_size=V, disabled=[V + 1])
    hf2 = FakeHF(p2)
    # fake encode: map chars to ids so that 'w'->1 'x'->2 'y'->3 with offsets
    class Enc:
        def __init__(self, s): self.ids = [{"w": 1, "x": 2, "y": 3}[c] for c in s]; self.offsets = [(i, i + 1) for i in range(len(s))]
    hf2.encode = lambda s, add_special_tokens=False: Enc(s)
    spans, em = EM.spans_from_text("ywxxy", hf2, p2)
    assert [e["new_id"] for e in em] == [V] and spans[1] == (1, 3)


# ------------------------------------------------------------------ P5' step 0b/0c: D21 fix and patch-aware cross-check
def test_first_emission_precision(patch):
    """An arm whose first emission is spurious in every answer must score 0, whatever happens after the divergence."""
    hf = FakeHF(patch)
    gen = [3, V, 2, V + 1]  # 'y' 'wx' 'x' 'xy'
    def pa(m0):
        em = EM.classify(EM.spans_from_gen_ids(gen, patch, hf)[1], m0, EM.first_divergence("ywxxxy", m0))
        return {"broken": True, "passes": False, "emissions": em}
    hijacked = [pa("yz")] * 10            # first emission spurious everywhere, second 'after'
    per, tot = EM.summarize(hijacked, patch, {V: "wx", V + 1: "xy"})
    assert tot["first_emission"]["first_emission_precision"] == 0.0 and tot["first_emission"]["first_spurious"] == 10
    assert tot["false_emission_rate"] == 0.5 and per[V].get("first_spurious") == 10  # legacy field still there
    mixed = hijacked + [pa("ywxz")] * 30  # 30 answers whose first emission is correct, divergence later
    _, tot = EM.summarize(mixed, patch, {})
    assert abs(tot["first_emission"]["first_emission_precision"] - 0.75) < 1e-9
    assert tot["first_emission"]["n_answers_with_emission"] == 40
    clean = [{"broken": False, "passes": True, "emissions": []}]
    assert EM.summarize(clean, patch, {})[1]["first_emission"]["first_emission_precision"] is None


def test_offline_false_emission_gate_file(tmp_path):
    gate = {"tokens_sha256": "abc", "eval_split": "HOLD", "per_token": {"125018": {"hold": {"fp": 0, "n_neg": 500, "tp": 40, "n_pos": 100}}, "125019": {"hold": {"fp": 9, "n_neg": 900, "tp": 10, "n_pos": 50}}}}
    (tmp_path / "output_gate.json").write_text(__import__("json").dumps(gate))
    r = EM.offline_false_emission(tmp_path, tokens_sha256="abc")
    assert r["false_positives"] == 9 and r["negatives"] == 1400 and abs(r["false_emission_rate"] - 9 / 1400) < 1e-12
    assert r["per_token"]["125018"]["rate"] == 0.0 and abs(r["per_token"]["125019"]["rate"] - 0.01) < 1e-12
    bad = EM.offline_false_emission(tmp_path / "output_gate.json", tokens_sha256="other")
    assert "error" in bad


def test_cross_check_patch_aware():
    from src.eval.sglang_run import cross_check_ok, cross_check_row
    # P4' R1 3312 pattern: 32,228 committed ids == 32,228 returned ids; the text re-encodes to 23,911 canonical tokens; 32,718 expanded
    r = {"question_id": "3312", "out_tokens": 32228, "out_tokens_T0": 23911, "out_tokens_expanded": 32718, "gen_ids": [1] * 32228, "nfe": {"spec_verify_ct": 10275}}
    x = cross_check_row(r)
    assert x["completion_minus_gen_ids"] == 0 and x["completion_minus_text_tokens"] == 8317 and x["canonical_reencode_gap"] == 8807 and cross_check_ok([x])
    # a real mismatch (engine count != returned ids) fails; EOS (+1) passes; verify > committed fails
    assert not cross_check_ok([cross_check_row({**r, "gen_ids": [1] * 32000})])
    assert cross_check_ok([cross_check_row({**r, "out_tokens": 32229})])
    assert not cross_check_ok([cross_check_row({**r, "nfe": {"spec_verify_ct": 40000}})])
    # no gen_ids (older runs): falls back to the text length as before
    assert cross_check_ok([cross_check_row({**r, "gen_ids": None, "out_tokens_T0": 32228})])
