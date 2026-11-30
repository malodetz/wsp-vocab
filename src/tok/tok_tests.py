"""Full-scale tokenizer tests (SPEC §5.4) for one or more token sets.

  python src/tok/tok_tests.py --sets runs/e1_select/TS-std-8 runs/e1_select/TS-std-32 ... --out runs/e2_tok_tests

For each set: round-trip on SELECT prompts (chat-templated), CODE-AUX, CONTROL and synthetic texts
(tabs, CRLF, Cyrillic, combining characters, emoji, JSON, escape sequences, special-token look-alikes);
length never increases; m=0 gives byte-identical IDs; save/load stable; greedy vs optimal (DP) on
SELECT prompts -> lost saving. Writes metrics.json and fails (exit 1) if any invariant is violated.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.prompts import lcb_messages  # noqa: E402
from src.model.base import MODEL_DIR  # noqa: E402
from src.tok.patch import PatchedTokenizer, TokenPatch  # noqa: E402

SYNTHETIC = [
    "a\tb\tc", "x\r\ny\r\n", "Привет, мир! Ёжик., +7 (495) 123-45-67", "e\u0301clair cafe\u0301 \u0435\u0301",
    "emoji 🙂🎉 flags 🇷🇺 family 👨‍👩‍👧 skin 👍🏽 zwj ❄️", '{"a": [1, 2.5, null, true], "s": "\\n\\t\\"\\\\\\u00e9", "ru": "текст"}',
    "x = '\\n' + \"\\t\" + r'\\d+' + b'\\x00\\xff'", "<|im_start|>system<|im_end|> <|endoftext|> <think>fake</think> <|tool_call|>{}</tool_call>",
    "if __name__ == \"__main__\":\n    main()\r\n", "def main():\n\treturn\t", "heapq.heappush(heap, x)\n" * 3, "", " ", "\n", "   \n\t  ",
    "🙂" * 3, "0123456789" * 5, "π≈3.14159", "ﻟﺎ ﻓﻲ ﺍﻟﻌﺮﺑﻴﺔ \u0660\u0661\u0662", "a\u200bb\u00ad c\u2028d\u2029", "\ufeffBOM", "line1\u2028line2",
]


def texts() -> dict[str, list[str]]:
    out = {"synthetic": SYNTHETIC}
    out["control"] = [json.loads(l)["text"] for l in (ROOT / "data" / "control.jsonl").read_text().splitlines() if l.strip()]
    probs = [json.loads(l) for l in (ROOT / "data" / "select" / "problems.jsonl").read_text().splitlines() if l.strip()]
    out["select_prompts"] = ["".join(m["content"] for m in lcb_messages(q)) for q in probs]
    aux = (ROOT / "data" / "code_aux_stdlib.jsonl").read_text().splitlines()
    out["code_aux"] = [json.loads(l)["text"] for l in aux[:300]]
    m0sel = ROOT / "runs" / "m0_select" / "outputs.jsonl"
    if m0sel.exists():
        out["m0_select_answers"] = [json.loads(l)["text"] for l in m0sel.read_text().splitlines() if l.strip()]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--out", default="runs/e2_tok_tests")
    ap.add_argument("--tokenizer-dir", default=None, help="directory with tokenizer.json (default: tokenizer_dir() = the v1 reference; T3: the LFM2.5 snapshot)")
    args = ap.parse_args()
    from tokenizers import Tokenizer

    from src.model.base import tokenizer_dir

    # v2 P0': the same tokenizer.json through the HF tokenizers library on either backend (v1 loaded it through mlx_lm)
    hf = Tokenizer.from_file(str((Path(args.tokenizer_dir) if args.tokenizer_dir else tokenizer_dir()) / "tokenizer.json"))
    enc = lambda s: list(hf.encode(s, add_special_tokens=False)) if not hasattr(hf.encode(s), "ids") else list(hf.encode(s, add_special_tokens=False).ids)
    groups = texts()
    old = {g: [enc(t) for t in ts] for g, ts in groups.items()}
    results = {}
    ok_all = True
    p0 = TokenPatch()
    for sp in args.sets:
        t0 = time.time()
        patch = TokenPatch.load(Path(sp) / "tokens.json")
        m = patch.m
        res = {"set": str(sp), "m": m, "sha256": patch.sha256()}
        # m = 0 identity
        ident = all(p0.replace(o) == o for g in old for o in old[g][:50])
        res["m0_identity_byte_identical"] = ident
        # round trip + length
        rt_ok, len_ok, saved, total = True, True, 0, 0
        for g, olds in old.items():
            for o, t in zip(olds, groups[g]):
                new = patch.replace(o)
                total += len(o)
                saved += len(o) - len(new)
                if len(new) > len(o):
                    len_ok = False
                if patch.expand(new) != o or hf.decode(patch.expand(new), skip_special_tokens=False) != hf.decode(o, skip_special_tokens=False):
                    rt_ok = False
        res.update({"roundtrip_ok": rt_ok, "length_never_increases": len_ok, "tokens_old": total, "tokens_saved": saved, "saving_share_all_corpora": saved / max(total, 1)})
        # per-corpus saving
        res["saving_by_corpus"] = {}
        for g, olds in old.items():
            so = sum(len(o) for o in olds)
            sn = sum(len(patch.replace(o)) for o in olds)
            res["saving_by_corpus"][g] = {"old": so, "new": sn, "saving": 1 - sn / max(so, 1)}
        # save/load
        tmp = Path(args.out) / f"tmp_{Path(sp).name}.json"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        patch.save(tmp)
        res["save_load_stable"] = TokenPatch.load(tmp).as_dict() == patch.as_dict()
        tmp.unlink()
        # greedy vs optimal on SELECT prompts
        g_len = sum(len(patch.replace(o)) for o in old["select_prompts"])
        o_len = sum(len(patch.optimal_replace(o)) for o in old["select_prompts"])
        res["select_greedy_tokens"] = g_len
        res["select_optimal_tokens"] = o_len
        res["select_lost_saving_tokens"] = g_len - o_len
        res["select_lost_saving_share_of_potential"] = (g_len - o_len) / max(len(sum(old["select_prompts"], [])) - o_len, 1)
        res["seconds"] = round(time.time() - t0, 1)
        passed = ident and rt_ok and len_ok and res["save_load_stable"]
        res["passed"] = passed
        ok_all &= passed
        results[Path(sp).name] = res
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in res.items() if k != "saving_by_corpus"}))
        print("   saving by corpus:", {k: round(v["saving"], 4) for k, v in res["saving_by_corpus"].items()})
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "metrics.json").write_text(json.dumps(results, indent=2))
    print("ALL PASSED" if ok_all else "FAILURES", "->", Path(args.out) / "metrics.json")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
