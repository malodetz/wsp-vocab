"""Token selection (SPEC §5.3).

  python src/tok/select.py --answers runs/m0_select/outputs.jsonl --out runs/e1_select

Candidates: n-grams of old IDs (n = 2..4) counted on SELECT prompts (chat-templated), M0 answers on
SELECT and CODE-AUX stdlib sources; plus "std" expressions (n up to 6) extracted from CODE-AUX text
(module.attr / builtin( ... ) over sys.stdlib_module_names + builtins).
Score:  G(a) = w_in * f_in(a) * (k-1) + w_out * f_out(a) * (k-1),  w_out = 1, w_in = 0.25.
f_in = occurrences in SELECT prompts, f_out = occurrences in M0 SELECT answers (a candidate must
occur in >= 3 distinct documents on a side to count there: removes literals of a single problem).
Exclusions: added/special tokens inside the sequence; a newline token followed by whitespace tokens
(variable-length indentation); sequences containing the prompt marker '###'.
Iterative: take the best -> mark its greedy matches as consumed -> recount the others -> next.
Token sets written: TS-std-8, TS-std-32, TS-gain-32, TS-gain-128 (tokens.json each + a report).
"""
from __future__ import annotations
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))  # allow "src.*" imports when run as a script

import argparse
import builtins
import collections
import json
import re
import sys
import time
from pathlib import Path

from src.model.base import FIRST_ADDED_ID, MODEL_DIR, V
from src.tok.patch import TokenPatch

ROOT = _ROOT
W_IN, W_OUT = 0.25, 1.0
MIN_DF = 3
TOPK_GENERAL = 20_000


def fold(seq) -> int:
    k = 0
    for t in seq:
        k = k * V + t
    return k


def unfold(k: int, n: int) -> tuple[int, ...]:
    out = []
    for _ in range(n):
        out.append(k % V)
        k //= V
    return tuple(reversed(out))


TOK_WRAPPER = None


def _ids(enc):
    """transformers.Tokenizer.encode -> list; tokenizers.Tokenizer.encode -> Encoding."""
    return list(enc) if isinstance(enc, (list, tuple)) else list(enc.ids)


def load_docs(hf, with_answers: str | None, prompts_path: Path, aux_path: Path) -> dict[str, list[list[int]]]:
    from src.eval.prompts import lcb_messages

    docs = {"prompt": [], "answer": [], "aux": []}
    for l in prompts_path.read_text().splitlines():
        if l.strip():
            q = json.loads(l)
            # D13: f_in is counted on the problem-specific text only (question + starter code); the fixed
            # chat-template / instruction boilerplate is identical for every problem and is not code.
            docs["prompt"].append(_ids(hf.encode(q["question_content"] + "\n" + (q["starter_code"] or ""), add_special_tokens=False)))
    if with_answers and Path(with_answers).exists():
        for l in Path(with_answers).read_text().splitlines():
            if l.strip():
                docs["answer"].append(_ids(hf.encode(json.loads(l)["text"], add_special_tokens=False)))
    for l in aux_path.read_text().splitlines():
        if l.strip():
            docs["aux"].append(_ids(hf.encode(json.loads(l)["text"], add_special_tokens=False)))
    return docs


def count_ngrams(docs: list[list[int]], n: int) -> tuple[collections.Counter, collections.Counter]:
    """returns (occurrences, document frequency) over runs that contain no boundary token (tuple keys, C-speed)."""
    occ, df = collections.Counter(), collections.Counter()
    for d in docs:
        seen = collections.Counter()
        run = []
        for t in list(d) + [FIRST_ADDED_ID]:
            if t < FIRST_ADDED_ID:
                run.append(t)
                continue
            if len(run) >= n:
                seen.update(zip(*[run[i:] for i in range(n)]))
            run = []
        occ.update(seen)
        df.update(seen.keys())
    return occ, df


KEYWORDS = {"import", "from", "as", "def", "return", "for", "in", "if", "else", "elif", "while", "with", "not", "and", "or", "None", "True", "False", "class", "try", "except", "raise", "pass", "break", "continue", "lambda", "yield", "global", "assert", "del", "finally", "is"}


def is_std_text(text: str) -> bool:
    """'standard-library names and expressions' (SPEC 5.3): every identifier is a stdlib module, a builtin or a
    keyword, and the text contains at least one '.' or '(' (compound expression)."""
    real = set(sys.stdlib_module_names) | set(dir(builtins))
    names = real | KEYWORDS
    toks = re.findall(r"[A-Za-z_]\w*", text)
    if not toks or not all(t in names for t in toks):
        return False
    if not any(t in real for t in toks):  # keywords alone (' is 0.', ' (if') are not standard-library expressions
        return False
    return ("." in text) or ("(" in text)


def std_expressions(aux_texts: list[str], hf) -> dict[str, int]:
    names = set(sys.stdlib_module_names) | set(dir(builtins))
    pat = re.compile(r"(?<![\w.])([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\.?\(?|\b[A-Za-z_]\w*\((?:\w+\))?)")
    cnt: collections.Counter = collections.Counter()
    for txt in aux_texts:
        for mobj in pat.finditer(txt):
            s = mobj.group(0)
            toks = re.findall(r"[A-Za-z_]\w*", s)
            if not toks or not all(t in names for t in toks):
                continue
            if "." not in s and "(" not in s:
                continue
            cnt[s] += 1
    return cnt


def occ_any(v: dict, occ_a: dict, s: tuple[int, ...]) -> bool:
    n = len(s)
    return n in occ_a and occ_a[n][0].get(s, 0) > 0


def seq_ok(hf, seq: tuple[int, ...], texts: dict[int, str]) -> bool:
    if any(t >= FIRST_ADDED_ID for t in seq):
        return False
    txt = "".join(texts[t] for t in seq)
    if "###" in txt:
        return False
    # newline followed by whitespace tokens (variable-length indentation)
    for a, b in zip(seq, seq[1:]):
        if texts[a].endswith("\n") and texts[b].strip() == "" and texts[b] != "":
            return False
    if txt.startswith("\n") and len(seq) > 1 and txt[1:].strip() == "" and len(txt) > 2:
        return False
    return True


def greedy_mark(doc: list[int], trie: dict, maxlen: int, covered: list[bool]) -> None:
    i, n = 0, len(doc)
    while i < n:
        t = doc[i]
        if t >= FIRST_ADDED_ID:
            i += 1
            continue
        node = trie.get(t)
        best_k, best_id = 0, None
        k = 1
        while node is not None:
            nid = node.get("__id__")
            if nid is not None:
                best_k, best_id = k, nid
            if i + k >= n or doc[i + k] >= FIRST_ADDED_ID:
                break
            node = node.get(doc[i + k])
            k += 1
        if best_id is not None:
            for j in range(i, i + best_k):
                covered[j] = True
            i += best_k
        else:
            i += 1


def occurrences(seq: tuple[int, ...], doc: list[int]) -> list[int]:
    n, k = len(doc), len(seq)
    first = seq[0]
    return [i for i in range(n - k + 1) if doc[i] == first and tuple(doc[i : i + k]) == seq and all(t < FIRST_ADDED_ID for t in doc[i : i + k])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default=str(ROOT / "data/select/problems.jsonl"))
    ap.add_argument("--aux", default=str(ROOT / "data/code_aux_stdlib.jsonl"))
    ap.add_argument("--answers", default=str(ROOT / "runs/m0_select/outputs.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "runs/e1_select"))
    ap.add_argument("--max-picks", type=int, default=128)
    ap.add_argument("--only-std", action="store_true", help="restrict the pool to std expressions (provisional TS-std without answer statistics)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    from mlx_lm import load

    _, tok = load(str(MODEL_DIR))
    hf = getattr(tok, "_tokenizer", None)  # HF tokenizers.Tokenizer inside the mlx-lm wrapper
    assert hf is not None, "expected the mlx-lm TokenizerWrapper over an HF tokenizers.Tokenizer"
    global TOK_WRAPPER
    TOK_WRAPPER = tok
    has_answers = Path(args.answers).exists()
    if not has_answers:
        print(f"WARNING: {args.answers} not found -> f_out = 0 (dry run only, not a valid selection)")
    aux_texts = [json.loads(l)["text"] for l in Path(args.aux).read_text().splitlines() if l.strip()]
    docs = load_docs(hf, args.answers if has_answers else None, Path(args.prompts), Path(args.aux))
    print(f"docs: prompts {len(docs['prompt'])} ({sum(map(len, docs['prompt']))} tok), answers {len(docs['answer'])} ({sum(map(len, docs['answer']))} tok), aux {len(docs['aux'])} ({sum(map(len, docs['aux']))} tok)  [{time.time()-t0:.0f}s]")

    # ---- candidate pool
    occ_p = {n: count_ngrams(docs["prompt"], n) for n in (2, 3, 4)}
    occ_a = {n: count_ngrams(docs["answer"], n) for n in (2, 3, 4)} if has_answers else {n: (collections.Counter(), collections.Counter()) for n in (2, 3, 4)}
    occ_x = {n: count_ngrams(docs["aux"], n) for n in (2, 3, 4)}
    cand: dict[tuple[int, ...], dict] = {}

    def add(seq: tuple[int, ...], is_std: bool, f_aux: int):
        if len(seq) < 2 or len(seq) > 6 or seq in cand:
            return
        cand[seq] = {"f_in": 0, "f_out": 0, "f_aux": f_aux, "std": is_std, "k": len(seq)}

    # general n-grams: propose those with aux or prompt or answer support
    for n in (2, 3, 4):
        for key, c in occ_x[n][0].most_common(TOPK_GENERAL):
            if occ_x[n][1][key] >= MIN_DF:
                add(tuple(key), False, c)
        for key, c in occ_p[n][0].most_common(TOPK_GENERAL):
            if occ_p[n][1][key] >= MIN_DF and key not in occ_x[n][0]:
                add(tuple(key), False, 0)
        for key, c in occ_a[n][0].most_common(TOPK_GENERAL):
            if occ_a[n][1][key] >= MIN_DF and key not in occ_x[n][0] and key not in occ_p[n][0]:
                add(tuple(key), False, 0)
    # std expressions
    texts_of: dict[int, str] = {}
    std_expr = std_expressions(aux_texts, hf)
    for s, c in std_expr.most_common(20_000):
        for variant in (s, " " + s.lstrip()):
            ids = tuple(_ids(hf.encode(variant, add_special_tokens=False)))
            if 2 <= len(ids) <= 6:
                add(ids, True, c)
    print(f"candidates: {len(cand)} ({sum(1 for v in cand.values() if v['std'])} std)  [{time.time()-t0:.0f}s]")

    # ---- validity + text
    vocab = hf.get_vocab()
    inv = {v: k for k, v in vocab.items()}
    need = sorted({t for s in cand for t in s})
    for t in need:
        texts_of[t] = hf.decode([t], skip_special_tokens=False)
    # D14: a candidate must occur in real code (CODE-AUX sources or model answers) somewhere; sequences that
    # only occur in problem statements are literals ("Input:", sample numbers in prose, ...).
    valid = {s: v for s, v in cand.items() if seq_ok(hf, s, texts_of) and (v["f_aux"] > 0 or occ_any(v, occ_a, s))}
    # context-tokenized n-grams whose text is a stdlib/builtin/keyword expression count as std candidates (TS-std sets)
    for s_, v_ in valid.items():
        if not v_["std"] and is_std_text("".join(texts_of[t] for t in s_).lstrip(" ")):
            v_["std"] = True
    print(f"std candidates after text marking: {sum(1 for v_ in valid.values() if v_['std'])}  [{time.time()-t0:.0f}s]")
    for s_, v_ in valid.items():
        n_ = v_["k"]
        if v_["f_aux"] == 0 and n_ <= 4:
            v_["f_aux"] = occ_x[n_][0].get(s_, 0)
    valid = {s_: v_ for s_, v_ in valid.items() if v_["f_aux"] > 0 or occ_any(v_, occ_a, s_)}
    if args.only_std:
        valid = {s_: v_ for s_, v_ in valid.items() if v_["std"]}
    print(f"valid after exclusions (D13/D14{' , std only' if args.only_std else ''}): {len(valid)}  [{time.time()-t0:.0f}s]")

    # ---- positions per side (one pass per document; n-gram key lookup), then lazy greedy selection
    import heapq

    keys_by_n = {n: {sq: sq for sq in valid if len(sq) == n} for n in (2, 3, 4, 5, 6)}
    pos = {"prompt": {}, "answer": {}, "aux": {}}
    # D20: positions inside fenced code blocks (``` parity) in answers, to require that a candidate is a CODE pattern
    fence_tok = hf.encode("```", add_special_tokens=False)
    fence_ids = tuple(fence_tok if isinstance(fence_tok, list) else fence_tok.ids)
    in_code = {"answer": [], "prompt": [], "aux": []}
    for side in pos:
        for di, d in enumerate(docs[side]):
            parity = 0
            flags = []
            for i in range(len(d)):
                if tuple(d[i : i + len(fence_ids)]) == fence_ids:
                    parity ^= 1
                    flags.append(True)
                    continue
                flags.append(parity == 1)
            in_code[side].append(flags)
            run_start = 0
            for i, t in enumerate(list(d) + [FIRST_ADDED_ID]):
                if t < FIRST_ADDED_ID:
                    continue
                run_end = i
                for a in range(run_start, run_end):
                    for n in range(2, 7):
                        if a + n > run_end:
                            break
                        sq = keys_by_n[n].get(tuple(d[a : a + n]))
                        if sq is not None:
                            pos[side].setdefault(sq, []).append((di, a))
                run_start = i + 1
    for side in pos:
        for sq in valid:
            pos[side].setdefault(sq, [])
    # D20: candidates with answer occurrences must have >= 50% of them inside fenced code blocks
    dropped = 0
    for sq in list(valid.keys()):
        pa = pos["answer"].get(sq, [])
        if pa:
            code = sum(1 for (di, a) in pa if in_code["answer"][di][a])
            if code / len(pa) < 0.5:
                del valid[sq]
                dropped += 1
    print(f"D20 code-pattern filter: dropped {dropped} candidates with <50% in-code answer occurrences; {len(valid)} left  [{time.time()-t0:.0f}s]")
    print(f"positions indexed: {sum(len(v) for side in pos for v in pos[side].values())} entries  [{time.time()-t0:.0f}s]")
    covered = {"prompt": [[False] * len(d) for d in docs["prompt"]], "answer": [[False] * len(d) for d in docs["answer"]], "aux": [[False] * len(d) for d in docs["aux"]]}
    trie: dict = {}
    selected: list[dict] = []

    provisional_aux = args.only_std and not has_answers  # provisional ranking without answer statistics: CODE-AUX occurrences

    def score(v) -> float:
        if provisional_aux:
            return v["f_aux"] * (v["k"] - 1)
        return (W_IN * v["f_in"] + W_OUT * v["f_out"]) * (v["k"] - 1)

    def recount(sq, v) -> None:
        k = v["k"]
        for side, w in (("prompt", "f_in"), ("answer", "f_out")):
            live = [p for p in pos[side][sq] if not any(covered[side][p[0]][p[1] + j] for j in range(k))]
            pos[side][sq] = live
            v[w] = len(live)

    for sq, v in valid.items():
        recount(sq, v)
    heap = [(-score(v), v["k"], sq) for sq, v in valid.items()]
    heapq.heapify(heap)
    counter = 0
    while len(selected) < args.max_picks and heap:
        negs, _, sq = heapq.heappop(heap)
        if sq not in valid:
            continue
        v = valid[sq]
        recount(sq, v)
        if heap and score(v) < -heap[0][0]:  # stale scores are upper bounds: a lower true score -> push back
            heapq.heappush(heap, (-score(v), v["k"], sq))
            continue
        if score(v) <= 0:
            break
        node = trie
        for t in sq[:-1]:
            node = node.setdefault(t, {})
        node[sq[-1]] = {**node.get(sq[-1], {}), "__id__": V + len(selected)}
        for side in ("prompt", "answer", "aux"):
            for di, d in enumerate(docs[side]):
                greedy_mark(d, trie, 6, covered[side][di])
        selected.append({"new_id": V + len(selected), "seq": list(sq), "text": "".join(texts_of[t] for t in sq), "k": v["k"], "std": v["std"], "f_in": v["f_in"], "f_out": v["f_out"], "f_aux": v["f_aux"], "G": score(v)})
        del valid[sq]
        counter += 1
        if counter % 8 == 0 or counter <= 8:
            print(f"[{time.time()-t0:.0f}s] pick {counter}: {selected[-1]['text']!r} k={v['k']} G={selected[-1]['G']:.1f} f_in={v['f_in']} f_out={v['f_out']} std={v['std']}")

    def write_set(name: str, items: list[dict]):
        if not items:
            return
        tokens = {it["new_id"]: it["seq"] for it in items}
        p = TokenPatch(tokens)
        d = out / name
        p.save(d / "tokens.json")
        (d / "selection.json").write_text(json.dumps(items, indent=1, ensure_ascii=False))
        print(f"{name}: m={len(items)} sum G={sum(it['G'] for it in items):.1f} -> {d}")

    write_set("TS-gain-128", selected[:128])
    write_set("TS-gain-32", selected[:32])
    std_items = [it for it in selected if it["std"]]
    write_set("TS-std-32", std_items[:32])
    write_set("TS-std-8", std_items[:8])
    (out / "selection_all.json").write_text(json.dumps(selected, indent=1, ensure_ascii=False))
    print(f"done in {time.time()-t0:.0f}s; picks={len(selected)}")


if __name__ == "__main__":
    main()
