"""Tokenizer patch, variant A (SPEC §5.1): addition of new IDs on top of the old tokenizer.

  encoding : text -> old tokenizer -> old IDs -> greedy left-to-right longest-match replacement (trie)
  decoding : new IDs -> expand into old IDs -> old decoder

New IDs are V, V+1, ..., V+m-1 with V = 248,320 (the embedding's row count). A new token is stored
as a sequence of old IDs, never as a string. Replacement never crosses an added/special token
(any ID >= 248,044: chat markers, <think>, tool tags, FIM, vision tokens), which is exactly where
role and message boundaries live after the chat template is applied. Length never increases.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.model.base import FIRST_ADDED_ID, V


class TokenPatch:
    def __init__(self, tokens: dict[str, list[int]] | dict[int, list[int]] | None = None, vocab_size: int = V, disabled=(), first_added_id: int = FIRST_ADDED_ID, mode: str = "add", reservoir: tuple[int, int] | None = None):
        self.V = vocab_size
        self.first_added_id = first_added_id  # ids >= this are added/special tokens: hard boundaries (Qwen3.5-4B: 248,044; T3: 124,893)
        self.mode = mode                      # 'add' (v1: new ids >= V) | 'replace' (v2 fixed-V: ids inside the reservoir rows, < V)
        self.reservoir = reservoir            # (lo, hi) inclusive, required in 'replace' mode
        self.seq_of: dict[int, tuple[int, ...]] = {}
        self.id_of: dict[tuple[int, ...], int] = {}
        self.disabled: set[int] = set(int(x) for x in (disabled or ()))  # A17/A23: kept for ID arithmetic and expansion, never produced by replace()
        if tokens:
            for k, seq in tokens.items():
                nid = int(k)
                seq = tuple(int(x) for x in seq)
                self._add(nid, seq)
        self._build()

    # ------------------------------------------------------------------ construction
    def _add(self, new_id: int, seq: tuple[int, ...]) -> None:
        if self.mode == "replace":
            if not self.reservoir or not (self.reservoir[0] <= new_id <= self.reservoir[1]) or new_id >= self.V:
                raise ValueError(f"replace mode: new id {new_id} must lie in the reservoir {self.reservoir} (below V={self.V})")
        elif new_id < self.V:
            raise ValueError(f"new id {new_id} < V={self.V}")
        if len(seq) < 2:
            raise ValueError("a new token must replace at least 2 old tokens")
        if any(t >= self.first_added_id for t in seq):
            raise ValueError("a new token may not contain added/special tokens")
        if seq in self.id_of:
            raise ValueError(f"duplicate sequence {seq}")
        self.seq_of[new_id] = seq
        self.id_of[seq] = new_id

    def _build(self) -> None:
        self._maxlen = max((len(s) for s in self.seq_of.values()), default=0)
        trie: dict = {}
        for seq, nid in self.id_of.items():
            if nid in self.disabled:
                continue  # disabled tokens are never produced (output masked as well in PatchedEngine)
            node = trie
            for t in seq[:-1]:
                node = node.setdefault(t, {})
            node[seq[-1]] = {**node.get(seq[-1], {}), "__id__": nid}
        self._trie = trie

    @property
    def m(self) -> int:
        return len(self.seq_of)

    @property
    def new_ids(self) -> set[int]:
        return set(self.seq_of)

    def as_dict(self) -> dict[str, list[int]]:
        return {str(k): list(v) for k, v in sorted(self.seq_of.items())}

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps({"tokens": self.as_dict(), "disabled": sorted(self.disabled)}, sort_keys=True).encode()).hexdigest()

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        d = {"V": self.V, "tokens": self.as_dict(), "first_added_id": self.first_added_id, "mode": self.mode}
        if self.reservoir:
            d["reservoir"] = list(self.reservoir)
        if self.disabled:
            d["disabled"] = sorted(self.disabled)
        path.write_text(json.dumps(d, indent=1))

    @classmethod
    def load(cls, path: Path | str) -> "TokenPatch":
        d = json.loads(Path(path).read_text())
        return cls(d["tokens"], vocab_size=d.get("V", V), disabled=d.get("disabled", ()), first_added_id=d.get("first_added_id", FIRST_ADDED_ID), mode=d.get("mode", "add"), reservoir=tuple(d["reservoir"]) if d.get("reservoir") else None)

    # ------------------------------------------------------------------ core operations
    def is_boundary(self, t: int) -> bool:
        return t >= self.first_added_id

    def replace(self, old_ids: list[int]) -> list[int]:
        """Greedy left-to-right longest match; matches never cross a boundary token."""
        if not self.id_of:
            return list(old_ids)
        out: list[int] = []
        i, n, L, trie = 0, len(old_ids), self._maxlen, self._trie
        while i < n:
            t = old_ids[i]
            if t >= self.first_added_id:
                out.append(t)
                i += 1
                continue
            # walk the trie as far as possible (staying inside the run of non-boundary tokens)
            node = trie.get(t)
            best_id, best_k = None, 0
            k = 1
            while node is not None:
                nid = node.get("__id__")
                if nid is not None:
                    best_id, best_k = nid, k
                if i + k >= n:
                    break
                nxt = old_ids[i + k]
                if nxt >= self.first_added_id:
                    break
                node = node.get(nxt)
                k += 1
            if best_id is not None:
                out.append(best_id)
                i += best_k
            else:
                out.append(t)
                i += 1
        return out

    def expand(self, ids: list[int]) -> list[int]:
        if not self.seq_of:
            return list(ids)
        out: list[int] = []
        for t in ids:
            s = self.seq_of.get(t)
            if s is None:
                out.append(t)
            else:
                out.extend(s)
        return out

    def old_length(self, ids: list[int]) -> int:
        if not self.seq_of:
            return len(ids)
        return sum(len(self.seq_of[t]) if t in self.seq_of else 1 for t in ids)

    def optimal_replace(self, old_ids: list[int]) -> list[int]:
        """Dynamic-programming replacement that minimises the output length (SPEC §5.4 comparison).
        Ties broken towards the longest match at the leftmost position."""
        if not self.id_of:
            return list(old_ids)
        n = len(old_ids)
        dp = [0] * (n + 1)
        choice: list[int] = [1] * (n + 1)
        for i in range(n - 1, -1, -1):
            best_k, best_len = 1, dp[i + 1] + 1
            if old_ids[i] < self.first_added_id:
                for k in range(min(self._maxlen, n - i), 1, -1):
                    if tuple(old_ids[i : i + k]) in self.id_of and self.id_of[tuple(old_ids[i : i + k])] not in self.disabled and all(t < self.first_added_id for t in old_ids[i + 1 : i + k]):
                        cand = dp[i + k] + 1
                        if cand < best_len:
                            best_k, best_len = k, cand
                            break
            dp[i], choice[i] = best_len, best_k
        out, i = [], 0
        while i < n:
            k = choice[i]
            out.append(self.id_of[tuple(old_ids[i : i + k])] if k > 1 else old_ids[i])
            i += k
        return out


# ---------------------------------------------------------------------- convenience wrappers
class PatchedTokenizer:
    """Old tokenizer (HF `tokenizers`) + patch: the model-facing encode/decode pair."""

    def __init__(self, hf_tokenizer, patch: TokenPatch):
        self.hf = hf_tokenizer
        self.patch = patch

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self.patch.replace(self.hf.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self.hf.decode(self.patch.expand(ids), skip_special_tokens=skip_special_tokens)
