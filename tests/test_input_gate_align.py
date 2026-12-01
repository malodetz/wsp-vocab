"""P54: the input gate compares the original and merged encodings at the SAME text positions, also after later merges."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.gates.input_gate import aligned_pairs  # noqa: E402


def test_alignment_through_later_merges():
    gen = [10, 11, 12, 13, 14, 15, 16, 17]          # merges (11,12)->100 at i=1 and (14,15,16)->101 at i=4
    occ = [(1, 2, 100), (4, 3, 101)]
    merged, spans, pairs = aligned_pairs(gen, occ, after=4)
    assert merged == [10, 100, 13, 101, 17]
    assert spans == [(1, 2, 100, 1), (3, 3, 101, 4)]
    # every pair: the merged item at pm ends at original index po
    ends = {0: 0, 1: 2, 2: 3, 3: 6, 4: 7}
    for po, pm, a, j in pairs:
        assert po == ends[pm]
    first = [(po, pm, j) for po, pm, a, j in pairs if a == 100]
    assert first == [(2, 1, 0), (3, 2, 1), (6, 3, 2), (7, 4, 3)]   # the P5' formula gave po = 2 + j -> 4, 5 at j = 2, 3 (wrong)
    second = [(po, pm, j) for po, pm, a, j in pairs if a == 101]
    assert second == [(6, 3, 0), (7, 4, 1)]


def test_no_merges_is_identity():
    merged, spans, pairs = aligned_pairs([1, 2, 3], [], after=16)
    assert merged == [1, 2, 3] and spans == [] and pairs == []
