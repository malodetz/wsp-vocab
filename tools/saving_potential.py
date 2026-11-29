#!/usr/bin/env python3
"""saving_potential.py — estimate how many tokens new vocabulary entries could save on YOUR chat logs.

Standalone (no mlx, no model weights). Needs: `pip install tokenizers` (and optionally `transformers` for the
chat template of messages). Never prints or writes raw log text: output is one JSON of aggregates plus a
ranked candidate list (token IDs, counts, scores); the `--no-strings` flag additionally suppresses the decoded
text of the candidates (IDs and counts only).

INPUT  (JSONL, one request per line, OpenAI-style). Recognised fields (first match wins):
  timestamp : "timestamp" | "ts" | "time" | "created" | "date"   (ISO-8601 string or epoch seconds / ms)
  input     : "request"."messages" | "messages"                  (list of {role, content})  -> chat template if the
              tokenizer has one and `transformers` is installed, else contents joined by "\\n"
            | "request"."prompt" | "prompt"                       (string)
  output    : "response"."choices"[0]."message"."content" | "response"."choices"[0]."text" | "response"."content"
            | "response" (string) | "completion" | "output" | "answer"

PROCEDURE (SPEC §5.3, adapted):
  * requests are sorted by timestamp; the first 80 % form the SELECT split, the last 20 % the HELD-OUT split.
  * candidates: sequences of 2..4 old token IDs (leading-space variants are different candidates), counted
    separately over input streams (f_in) and output streams (f_out); a candidate must occur in >= --min-df
    distinct requests on a side to count there; sequences containing added/special tokens, or a newline token
    followed by whitespace tokens (variable indentation), are excluded.
  * score G = w_in * f_in * (k-1) + w_out * f_out * (k-1), w_out = 1, w_in = 0.25 (--w-in).
  * selection: overlap-aware greedy on the SELECT split (take the best, mark its occurrences as consumed,
    recount, repeat) up to --max-m; the held-out saving is then measured by ACTUAL re-tokenisation (greedy
    left-to-right longest match) at m = 32, 128, 512, 2048 (or the largest m available).

OUTPUT: one JSON (--out, default stdout) with aggregates and the top-50 candidates (--top).

  python tools/saving_potential.py --logs chats.jsonl --tokenizer Qwen/Qwen3.5-4B --out potential.json
  python tools/saving_potential.py --logs chats.jsonl --tokenizer /path/to/tokenizer_dir --no-strings
"""
from __future__ import annotations

import argparse
import datetime as _dt
import heapq
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

W_OUT = 1.0
MSGS = ("messages", "prompt", "input", "request", "context", "history")
OUT_KEYS = ("response", "completion", "output", "answer", "result")


# ----------------------------------------------------------------------------- parsing
def _parse_ts(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return v / 1000.0 if v > 1e11 else float(v)
    if isinstance(v, str):
        s = v.strip()
        try:
            f = float(s)
            return f / 1000.0 if f > 1e11 else f
        except ValueError:
            pass
        try:
            return _dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def extract(record: dict):
    """-> (timestamp or None, input_text, output_text, used_chat_template_messages or None)."""
    ts = None
    for k in ("timestamp", "ts", "time", "created", "date", "created_at"):
        if k in record:
            ts = _parse_ts(record[k])
            if ts is not None:
                break
    req = record.get("request") if isinstance(record.get("request"), dict) else record
    inp, msgs = None, None
    if isinstance(req, dict):
        if isinstance(req.get("messages"), list):
            msgs = req["messages"]
        elif isinstance(req.get("prompt"), str):
            inp = req["prompt"]
    if inp is None and msgs is None:
        for k in MSGS:
            v = record.get(k)
            if isinstance(v, list) and v and isinstance(v[0], dict):
                msgs = v
                break
            if isinstance(v, str):
                inp = v
                break
    resp = record.get("response", record.get("completion", record.get("output", record.get("answer"))))
    out = None
    if isinstance(resp, dict):
        ch = resp.get("choices")
        if isinstance(ch, list) and ch:
            c0 = ch[0]
            if isinstance(c0, dict):
                m = c0.get("message")
                if isinstance(m, dict) and isinstance(m.get("content"), str):
                    out = m["content"]
                elif isinstance(c0.get("text"), str):
                    out = c0["text"]
        if out is None and isinstance(resp.get("content"), str):
            out = resp["content"]
        if out is None and isinstance(resp.get("output_text"), str):
            out = resp["output_text"]
    elif isinstance(resp, str):
        out = resp
    if out is None:
        for k in OUT_KEYS:
            v = record.get(k)
            if isinstance(v, str):
                out = v
                break
    if inp is None and msgs is None:
        return ts, None, out, None
    return ts, inp, out, msgs


# ----------------------------------------------------------------------------- tokenizer
class Tok:
    def __init__(self, name_or_path: str):
        from tokenizers import Tokenizer

        self.tk = Tokenizer.from_pretrained(name_or_path) if not Path(name_or_path).exists() else Tokenizer.from_file(str(Path(name_or_path) / "tokenizer.json"))
        added = self.tk.get_added_tokens_decoder()  # special tokens are added tokens with special=True
        self.boundary = set(added.keys())
        self._chat = None
        try:  # optional: chat template via transformers (works for hub names and local directories)
            from transformers import AutoTokenizer

            ht = AutoTokenizer.from_pretrained(name_or_path)
            if getattr(ht, "chat_template", None):
                self._chat = ht
        except Exception:
            self._chat = None

    def encode(self, text: str) -> list[int]:
        return self.tk.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        if not texts:
            return []
        return [e.ids for e in self.tk.encode_batch(texts, add_special_tokens=False)]

    def encode_messages(self, messages: list[dict]) -> list[int]:
        if self._chat is not None:
            try:
                out = self._chat.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
                # transformers returns a list of ids (older) or a BatchEncoding dict with input_ids (newer)
                if isinstance(out, dict):
                    seq = out["input_ids"]
                    seq = seq[0] if seq and isinstance(seq[0], (list, tuple)) else seq
                    return [int(x) for x in seq]
                if isinstance(out, str):
                    return self.encode(out)
                if hasattr(out, "ids"):
                    out = out.ids
                return [int(x) for x in out]
            except Exception:
                pass
        parts = []
        for m in messages:
            if isinstance(m, dict):
                c = m.get("content", "")
                parts.append(c if isinstance(c, str) else json.dumps(c))
        return self.encode("\n".join(parts))

    def decode(self, ids: list[int]) -> str:
        return "".join(self.tk.decode([i], skip_special_tokens=False) for i in ids)


# ----------------------------------------------------------------------------- candidates
def count_ngrams(streams, n, boundary):
    occ, df = Counter(), Counter()
    for s in streams:
        seen = Counter()
        run = []
        for t in list(s) + [None]:
            if t is not None and t not in boundary:
                run.append(t)
                continue
            if len(run) >= n:
                seen.update(zip(*[run[i:] for i in range(n)]))
            run = []
        occ.update(seen)
        df.update(seen.keys())
    return occ, df


def seq_ok(seq, decode_tok, boundary):
    if any(t in boundary for t in seq):
        return False
    txts = [decode_tok(t) for t in seq]
    for a, b in zip(txts, txts[1:]):
        if a.endswith("\n") and b.strip() == "" and b != "":
            return False
    return True


class Trie:
    __slots__ = ("children", "nid")

    def __init__(self):
        self.children = {}
        self.nid = None


def trie_insert(root: Trie, seq, nid):
    node = root
    for t in seq[:-1]:
        node = node.children.setdefault(t, Trie())
    last = node.children.get(seq[-1])
    if last is None:
        last = node.children[seq[-1]] = Trie()
    last.nid = nid


def greedy_replace(ids, root: Trie, maxlen, boundary):
    out, i, n = [], 0, len(ids)
    while i < n:
        t = ids[i]
        if t in boundary:
            out.append(t)
            i += 1
            continue
        node = root.children.get(t)
        best_k, best_id = 0, None
        k = 1
        while node is not None:
            if node.nid is not None:
                best_k, best_id = k, node.nid
            if i + k >= n or ids[i + k] in boundary:
                break
            node = node.children.get(ids[i + k])
            k += 1
        if best_id is not None:
            out.append(best_id)
            i += best_k
        else:
            out.append(t)
            i += 1
    return out


def greedy_mark(ids, root: Trie, boundary, covered, side_positions):
    """Mark positions consumed by the current selection; returns set of candidate sequences touched (for recount)."""
    touched = set()
    i, n = 0, len(ids)
    while i < n:
        t = ids[i]
        if t in boundary:
            i += 1
            continue
        node = root.children.get(t)
        best_k, best_id = 0, None
        k = 1
        while node is not None:
            if node.nid is not None:
                best_k, best_id = k, node.nid
            if i + k >= n or ids[i + k] in boundary:
                break
            node = node.children.get(ids[i + k])
            k += 1
        if best_id is not None:
            for j in range(i, i + best_k):
                covered[j] = True
            i += best_k
        else:
            i += 1
    return touched


# ----------------------------------------------------------------------------- main procedure
def select_tokens(sel_in, sel_out, tok: Tok, w_in: float, min_df: int, max_m: int, top: int, want_text: bool, log):
    boundary = tok.boundary
    cache: dict[int, str] = {}

    def dt(t):
        s = cache.get(t)
        if s is None:
            s = cache[t] = tok.decode([t])
        return s

    occ = {"in": {}, "out": {}}
    df = {"in": {}, "out": {}}
    for n in (2, 3, 4):
        o, d = count_ngrams(sel_in, n, boundary)
        occ["in"][n], df["in"][n] = o, d
        o, d = count_ngrams(sel_out, n, boundary)
        occ["out"][n], df["out"][n] = o, d
    cand: dict[tuple, dict] = {}
    for side in ("in", "out"):
        for n in (2, 3, 4):
            for key, c in occ[side][n].items():
                if df[side][n][key] >= min_df:
                    v = cand.setdefault(key, {"f_in": 0, "f_out": 0, "k": n})
                    v["f_" + side] = c
    log(f"candidates with df>={min_df} on a side: {len(cand)}")
    valid = {s: v for s, v in cand.items() if seq_ok(s, dt, boundary)}
    log(f"valid after exclusions: {len(valid)}")
    # index positions on the select split for the overlap-aware recount
    keys_by_n = {n: {s for s in valid if len(s) == n} for n in (2, 3, 4)}
    pos = {"in": {}, "out": {}}
    for side, streams in (("in", sel_in), ("out", sel_out)):
        for di, s in enumerate(streams):
            run_start = 0
            for i, t in enumerate(list(s) + [None]):
                if t is not None and t not in boundary:
                    continue
                run_end = i
                for a in range(run_start, run_end):
                    for n in range(2, 5):
                        if a + n > run_end:
                            break
                        key = tuple(s[a : a + n])
                        if key in keys_by_n[n]:
                            pos[side].setdefault(key, []).append((di, a))
                run_start = i + 1
    covered = {"in": [bytearray(len(s)) for s in sel_in], "out": [bytearray(len(s)) for s in sel_out]}
    root = Trie()
    picks = []

    def G(v):
        return (w_in * v["f_in"] + W_OUT * v["f_out"]) * (v["k"] - 1)

    def recount(s, v):
        k = v["k"]
        for side in ("in", "out"):
            cov, P = covered[side], pos[side]
            live = [p for p in P.get(s, []) if not any(cov[p[0]][p[1] + j] for j in range(k))]
            P[s] = live
            v["f_" + side] = len(live)

    for s, v in valid.items():
        recount(s, v)
    heap = [(-G(v), v["k"], s) for s, v in valid.items()]
    heapq.heapify(heap)
    while len(picks) < max_m and heap:
        negs, _, s = heapq.heappop(heap)
        if s not in valid:
            continue
        v = valid[s]
        recount(s, v)
        if heap and G(v) < -heap[0][0]:
            heapq.heappush(heap, (-G(v), v["k"], s))
            continue
        if G(v) <= 0:
            break
        nid = len(picks)
        trie_insert(root, s, nid)
        # overlap-aware: the pick's live occurrences are consumed (leftmost-longest greedy would take exactly these)
        for side in ("in", "out"):
            cov = covered[side]
            for (di, a) in pos[side].get(s, []):
                for j in range(v["k"]):
                    cov[di][a + j] = 1
        picks.append({"new_id": nid, "seq": list(s), "k": v["k"], "f_in": v["f_in"], "f_out": v["f_out"], "G": G(v), **({"text": "".join(dt(t) for t in s)} if want_text else {})})
        del valid[s]
        if len(picks) % 256 == 0:
            log(f"  picked {len(picks)}")
    return picks


def saving_at(streams, picks, m, boundary, root_cache):
    if m not in root_cache:
        r = Trie()
        for p in picks[:m]:
            trie_insert(r, tuple(p["seq"]), p["new_id"])
        ml = max((p["k"] for p in picks[:m]), default=0)
        root_cache[m] = (r, ml)
    root, ml = root_cache[m]
    old = sum(len(s) for s in streams)
    new = sum(len(greedy_replace(s, root, ml, boundary)) for s in streams)
    return {"old_tokens": old, "new_tokens": new, "saving": (1 - new / old) if old else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", required=True, help="JSONL file of OpenAI-style chat requests/responses with timestamps")
    ap.add_argument("--tokenizer", required=True, help="Hugging Face tokenizer name or local path (directory with tokenizer.json)")
    ap.add_argument("--out", default=None, help="output JSON path (default: stdout)")
    ap.add_argument("--w-in", type=float, default=0.25)
    ap.add_argument("--min-df", type=int, default=3, help="minimum distinct requests per side for a candidate to count")
    ap.add_argument("--max-m", type=int, default=2048)
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--max-docs", type=int, default=0, help="use only the first N requests after sorting (0 = all)")
    ap.add_argument("--no-strings", action="store_true", help="never decode candidates: token IDs and counts only")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    log = (lambda *a, **k: None) if args.quiet else (lambda msg: print(msg, file=sys.stderr, flush=True))

    t0 = time.time()
    tok = Tok(args.tokenizer)
    rows = []
    n_bad = 0
    with open(args.logs, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                n_bad += 1
                continue
            ts, inp, out, msgs = extract(rec)
            rows.append([ts if ts is not None else float("inf"), inp, msgs, out])
    rows.sort(key=lambda r: r[0])
    if args.max_docs:
        rows = rows[: args.max_docs]
    n = len(rows)
    if n == 0:
        print(json.dumps({"error": "no usable rows", "bad_lines": n_bad}), file=sys.stderr)
        sys.exit(2)
    n_sel = max(1, min(n - 1, round(0.8 * n))) if n > 1 else 1
    sel, held = rows[:n_sel], rows[n_sel:] if n > 1 else rows[:0]

    def encode_side(part, which):
        if which == "in":
            items = [r for r in part if r[1] is not None or r[2] is not None]
            msgs = [r[2] for r in items if r[2] is not None]
            texts = [r[1] for r in items if r[1] is not None]
            out = []
            for r in items:
                if r[2] is not None:
                    out.append(tok.encode_messages(r[2]))
            out.extend(tok.encode_batch(texts))
            return out
        texts = [r[3] for r in part if r[3] is not None]
        return tok.encode_batch(texts)

    sel_in, sel_out = encode_side(sel, "in"), encode_side(sel, "out")
    held_in, held_out = encode_side(held, "in"), encode_side(held, "out")
    log(f"rows {n} (bad {n_bad}); select {len(sel)} / held-out {len(held)}; tokens select in/out {sum(map(len, sel_in))}/{sum(map(len, sel_out))}, held-out {sum(map(len, held_in))}/{sum(map(len, held_out))}  [{time.time()-t0:.0f}s]")

    picks = select_tokens(sel_in, sel_out, tok, args.w_in, args.min_df, args.max_m, args.top, not args.no_strings, log)
    log(f"picked {len(picks)} candidates in {time.time()-t0:.0f}s")

    root_cache = {}
    ms = [m for m in (32, 128, 512, 2048) if m <= len(picks)] or ([len(picks)] if picks else [])
    heldout = {f"m={m}": {"input": saving_at(held_in, picks, m, tok.boundary, root_cache), "output": saving_at(held_out, picks, m, tok.boundary, root_cache)} for m in ms}
    select = {f"m={m}": {"input": saving_at(sel_in, picks, m, tok.boundary, root_cache), "output": saving_at(sel_out, picks, m, tok.boundary, root_cache)} for m in ms}
    out = {
        "tool": "saving_potential.py", "logs_file": Path(args.logs).name, "tokenizer": args.tokenizer, "chat_template_used": tok._chat is not None,
        "params": {"w_in": args.w_in, "w_out": W_OUT, "min_df": args.min_df, "ngram": "2-4", "split": "first 80% select / last 20% held-out by timestamp", "no_strings": args.no_strings},
        "rows": {"total": n, "bad_lines": n_bad, "select": len(sel), "heldout": len(held)},
        "tokens": {"select_input": sum(map(len, sel_in)), "select_output": sum(map(len, sel_out)), "heldout_input": sum(map(len, held_in)), "heldout_output": sum(map(len, held_out))},
        "n_candidates_picked": len(picks),
        "heldout_saving": heldout, "select_saving": select,
        "top_candidates": picks[: args.top],
        "elapsed_s": round(time.time() - t0, 1),
        "note": "saving = 1 - new_tokens/old_tokens by actual greedy re-tokenisation; input side counts messages (chat template if available), output side counts response text; new IDs are 0..m-1 here (real IDs start at the model's V)",
    }
    js = json.dumps(out, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(js + "\n", encoding="utf-8")
        log(f"wrote {args.out}")
    else:
        print(js)


if __name__ == "__main__":
    main()
