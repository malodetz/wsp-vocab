"""E0.5 — build and freeze the auxiliary corpora of SPEC §4.

CODE-AUX  : Python 3.13 standard-library sources from the local interpreter (data/code_aux_stdlib.jsonl).
CONTROL   : 200 short non-code texts (data/control.jsonl): English + Russian prose streamed from
            Wikimedia Wikipedia (CC BY-SA 4.0), plus synthetic JSON and number texts (seed 0).

Run: . .venv/bin/activate && python src/eval/build_corpora.py
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
N_PROSE = 50   # per language
N_JSON = 50
N_NUM = 50
MIN_LEN, MAX_LEN = 200, 800
EXCLUDE_DIRS = {"site-packages", "test", "tests", "idlelib", "idle_test", "lib2to3", "tkinter", "config-3.13-darwin", "__pycache__"}


def stdlib_sources() -> list[dict]:
    base = Path(sys.base_prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
    out = []
    for p in sorted(base.rglob("*.py")):
        rel = p.relative_to(base)
        if any(part in EXCLUDE_DIRS for part in rel.parts[:-1]) or p.name.startswith("test_"):
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        if src.strip():
            out.append({"id": f"stdlib:{rel.as_posix()}", "text": src})
    return out


def wiki_paragraphs(lang: str, n: int, seed: int) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train", streaming=True)
    rng = random.Random(seed)
    got: list[str] = []
    seen = 0
    for art in ds:
        seen += 1
        text = re.sub(r"\s+", " ", art["text"]).strip()
        # take the first paragraph that is long enough and is not a heading/list
        for para in re.split(r"(?<=\.)\s+(?=[A-ZА-ЯЁ])", text):
            if MIN_LEN <= len(para) <= MAX_LEN and not para.startswith(("|", "*", "#", "!")) and rng.random() < 0.6:
                got.append(para)
                break
        if len(got) >= n or seen > 5000:
            break
    return got


def synthetic_json(rng: random.Random, n: int) -> list[str]:
    keys = ["id", "name", "value", "tags", "active", "created", "owner", "count", "price", "meta"]
    out = []
    for _ in range(n):
        obj = {
            rng.choice(keys): rng.randint(0, 10**6),
            rng.choice(keys): rng.choice(["alpha", "beta", "gamma", "delta", "запись", "элемент"]),
            rng.choice(keys): [rng.randint(1, 999) for _ in range(rng.randint(2, 6))],
            rng.choice(keys): {rng.choice(keys): rng.choice([True, False, None, round(rng.uniform(0, 1000), 2)])},
        }
        s = json.dumps(obj, ensure_ascii=not rng.random() < 0.3, indent=rng.choice([None, 2]))
        out.append(s[:MAX_LEN])
    return out


def synthetic_numbers(rng: random.Random, n: int) -> list[str]:
    out = []
    for _ in range(n):
        kind = rng.choice(["int", "dec", "phone", "date", "version", "list", "money"])
        if kind == "int":
            s = f"{rng.randint(0, 10**rng.randint(3, 18))}"
        elif kind == "dec":
            s = f"{rng.uniform(-1e6, 1e6):.{rng.randint(2, 8)}f}"
        elif kind == "phone":
            s = f"+{rng.randint(1, 7)} ({rng.randint(100, 999)}) {rng.randint(100, 999)}-{rng.randint(10, 99)}-{rng.randint(10, 99)}"
        elif kind == "date":
            s = f"{rng.randint(1, 28):02d}.{rng.randint(1, 12):02d}.{rng.randint(1990, 2030)} {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}"
        elif kind == "version":
            s = f"v{rng.randint(0, 9)}.{rng.randint(0, 30)}.{rng.randint(0, 50)} (build {rng.randint(1000, 99999)})"
        elif kind == "list":
            s = ", ".join(str(rng.randint(0, 10**6)) for _ in range(rng.randint(8, 25)))
        else:
            s = f"{rng.randint(1, 9)},{rng.randint(0, 999):03d}.{rng.randint(0, 99):02d} {rng.choice(['USD', 'EUR', 'RUB', '₽', '$', '€'])}"
        out.append(s)
    return out


def main() -> None:
    rng = random.Random(0)
    # CODE-AUX (stdlib part; M0 answers on SELECT are appended at E0.6)
    std = stdlib_sources()
    with (ROOT / "data" / "code_aux_stdlib.jsonl").open("w") as f:
        for r in std:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"CODE-AUX stdlib: {len(std)} files, {sum(len(r['text']) for r in std)/1e6:.1f} M chars, python {sys.version.split()[0]}")

    # CONTROL
    en = wiki_paragraphs("en", N_PROSE, seed=1)
    ru = wiki_paragraphs("ru", N_PROSE, seed=2)
    js = synthetic_json(rng, N_JSON)
    nm = synthetic_numbers(rng, N_NUM)
    rows = (
        [{"id": f"control_en_{i:03d}", "kind": "english", "source": "wikimedia/wikipedia 20231101.en (CC BY-SA 4.0)", "text": t} for i, t in enumerate(en)]
        + [{"id": f"control_ru_{i:03d}", "kind": "russian", "source": "wikimedia/wikipedia 20231101.ru (CC BY-SA 4.0)", "text": t} for i, t in enumerate(ru)]
        + [{"id": f"control_json_{i:03d}", "kind": "json", "source": "synthetic (seed 0)", "text": t} for i, t in enumerate(js)]
        + [{"id": f"control_num_{i:03d}", "kind": "numbers", "source": "synthetic (seed 0)", "text": t} for i, t in enumerate(nm)]
    )
    out = ROOT / "data" / "control.jsonl"
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"CONTROL: {len(rows)} texts (en {len(en)}, ru {len(ru)}, json {len(js)}, num {len(nm)}) -> {out.name} sha256 {h}")
    import collections
    print("lengths by kind (median chars):", {k: sorted(len(r['text']) for r in rows if r['kind'] == k)[len([r for r in rows if r['kind']==k])//2] for k in ('english', 'russian', 'json', 'numbers')})


if __name__ == "__main__":
    main()
    # datasets' streaming HTTP threads can hang at interpreter shutdown; everything is already flushed
    sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
