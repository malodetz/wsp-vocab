"""SPEC §5.4 tokenizer tests on a hand-made candidate set (fast, CPU only, no GPU).
The full-scale run over SELECT / CODE-AUX / CONTROL with the selected sets is src/tok/tok_tests.py (E2)."""
import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer

from src.model.base import FIRST_ADDED_ID, V, tokenizer_dir
from src.tok.patch import PatchedTokenizer, TokenPatch

CANDIDATES = [
    "heapq.heappush(", "sys.stdin.readline", "import sys", "def main():", 'if __name__ == "__main__":',
    "map(int, input().split())", "\\n    return ", "    return ", "collections.defaultdict(", "math.inf",
    "input()", "print(", "for _ in range(", "):", " = ", "\\n", "Привет", "🙂",
]
SYNTHETIC = [
    "a\tb\tc", "line1\r\nline2\r\n", "Привет, мир! Ёжик.", "e\u0301clair cafe\u0301", "emoji 🙂🎉 flags 🇷🇺 family 👨‍👩‍👧",
    '{"a": [1, 2.5, null, true], "s": "\\n\\t\\"\\\\\\u00e9"}', "x = '\\n' + \"\\t\" + r'\\d+'",
    "<|im_start|>system<|im_end|> text with <|endoftext|> and <think>fake</think> and <|tool_call|>",
    "if __name__ == \"__main__\":\n    main()\n", "def main():\n    return\n", "heapq.heappush(heap, x)",
    "", " ", "\n", "   \n\t  ", "🙂" * 3, "0123456789" * 5, "π≈3.14159", "ﻟﺎ ﻓﻲ ﺍﻟﻌﺮﺑﻴﺔ",
]


@pytest.fixture(scope="module")
def hf() -> Tokenizer:
    return Tokenizer.from_file(str(tokenizer_dir() / "tokenizer.json"))


@pytest.fixture(scope="module")
def patch(hf) -> TokenPatch:
    tokens = {}
    for i, s in enumerate(CANDIDATES):
        ids = hf.encode(s, add_special_tokens=False).ids
        if len(ids) >= 2 and all(t < FIRST_ADDED_ID for t in ids):
            tokens[V + i] = ids
    return TokenPatch(tokens)


def _texts() -> list[str]:
    root = Path(__file__).resolve().parents[1]
    texts = list(SYNTHETIC)
    texts += [json.loads(l)["text"] for l in (root / "data" / "control.jsonl").read_text().splitlines()]
    sel = (root / "data" / "select" / "problems.jsonl").read_text().splitlines()[:40]
    texts += [json.loads(l)["question_content"] + "\n" + (json.loads(l)["starter_code"] or "") for l in sel]
    aux = (root / "data" / "code_aux_stdlib.jsonl").read_text().splitlines()[:60]
    texts += [json.loads(l)["text"] for l in aux]
    return texts


def test_ids_start_at_V_and_sequences_have_no_specials(patch):
    for nid, seq in patch.seq_of.items():
        assert nid >= V
        assert len(seq) >= 2
        assert all(t < FIRST_ADDED_ID for t in seq)
    assert patch.m >= 10


def test_m0_is_byte_identical_to_old_tokenizer(hf):
    p0 = TokenPatch()
    for t in _texts()[:200]:
        old = hf.encode(t, add_special_tokens=False).ids
        assert p0.replace(old) == old
        assert p0.expand(old) == old
    assert p0.new_ids == set()


def test_roundtrip_decode_identical_and_length_never_increases(hf, patch):
    assert patch.m > 0
    worst = 0
    for t in _texts():
        old = hf.encode(t, add_special_tokens=False).ids
        new = patch.replace(old)
        assert len(new) <= len(old), t
        assert patch.expand(new) == old, t
        # the OLD decoder alone cannot decode new IDs (it drops them) -> decoding must expand first (SPEC §5.1)
        assert hf.decode(patch.expand(new), skip_special_tokens=False) == hf.decode(old, skip_special_tokens=False), t
        assert PatchedTokenizer(hf, patch).decode(new) == hf.decode(old, skip_special_tokens=False), t
        if any(x in patch.new_ids for x in new):
            assert hf.decode(new, skip_special_tokens=False) != hf.decode(old, skip_special_tokens=False)
        assert patch.old_length(new) == len(old)
        worst = max(worst, len(old) - len(new))
    assert worst > 0  # the candidate set actually fires somewhere


def test_boundaries_never_crossed(hf, patch):
    # a candidate split by a special token must not match across it
    pt = PatchedTokenizer(hf, patch)
    a, b = "heapq.heappush", "("  # together they form a candidate
    ids = pt.hf.encode(a, add_special_tokens=False).ids + [248045] + pt.hf.encode(b, add_special_tokens=False).ids  # <|im_start|> in the middle
    out = patch.replace(ids)
    assert 248045 in out and not any(t in patch.new_ids for t in out)
    # chat template markers are boundaries
    assert patch.is_boundary(248045) and patch.is_boundary(248046) and not patch.is_boundary(100)


def test_save_load_roundtrip(tmp_path, patch):
    p = tmp_path / "tokens.json"
    patch.save(p)
    q = TokenPatch.load(p)
    assert q.as_dict() == patch.as_dict() and q.sha256() == patch.sha256()
    assert q.expand(q.replace([1, 2, 3])) == [1, 2, 3]


def test_greedy_vs_optimal(hf, patch):
    # construct a case where greedy is suboptimal: candidates "ab" and "bcd" over ids a,b,c,d
    tp = TokenPatch({V: [1, 2], V + 1: [2, 3, 4]})
    ids = [1, 2, 3, 4]
    g, o = tp.replace(ids), tp.optimal_replace(ids)
    assert len(o) <= len(g) and tp.expand(o) == ids and tp.expand(g) == ids


def test_patched_tokenizer_wrapper(hf, patch):
    pt = PatchedTokenizer(hf, patch)
    for t in _texts()[10:60]:
        assert pt.decode(pt.encode(t)) == hf.decode(hf.encode(t, add_special_tokens=False).ids)
