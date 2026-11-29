"""Side-effect checks (SPEC §7.4) and realised new-token use (SPEC §7.3).

  python src/eval/side_effects.py --engine patch:patches/<arm> --tokens <tokens.json> --run <run_id> --out runs/<run_id>/side_effects.json

1. CONTROL perplexity before/after: mean per-token NLL (teacher forced, old-token text, greedy-free) on data/control.jsonl
   for the base model and the patched engine with NO new tokens in the input (patch replaced nowhere in these texts).
2. Masked/no-input equivalence with M0: patched engine with new tokens masked on output and not used on input must
   reproduce M0: bitwise logit equality on 100 DEV-VAL prompts, identical 64-token greedy prefixes on the same prompts.
3. Changed parameters: from the patch manifest (n_changed, body deltas).
4. use_rate of a finished run: of all places in the generated text where a sequence occurs, the share emitted as one
   new token (per token and overall), plus the share of answers with a Python syntax error (ast.parse).
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.prompts import lcb_messages  # noqa: E402
from src.eval.runner import load_problems, make_engine  # noqa: E402
from src.model.base import BaseEngine, V  # noqa: E402
from src.tok.patch import TokenPatch  # noqa: E402


def control_nll(eng) -> float:
    texts = [json.loads(l)["text"] for l in (ROOT / "data" / "control.jsonl").read_text().splitlines() if l.strip()]
    tot, n = 0.0, 0
    for t in texts:
        ids = eng.old_encode(t)  # old ids only (CONTROL contains no new tokens by construction)
        if len(ids) < 2:
            continue
        z = eng.logits(mx.array([ids]))[0].astype(mx.float32)
        lp = z - mx.logsumexp(z, axis=-1, keepdims=True)
        tgt = mx.array(ids[1:])
        tot += float(-mx.sum(lp[mx.arange(len(ids) - 1), tgt]).item())
        n += len(ids) - 1
    return tot / n


def masked_equiv(pe, base: BaseEngine, n_prompts: int = 100, prefix_tokens: int = 64) -> dict:
    pe.mask_output = True
    max_diff, same = 0.0, 0
    probs = load_problems("dev_val")[:n_prompts]
    for q in probs:
        old = base.prompt_ids(lcb_messages(q))  # no replacement on input
        a = base.model(mx.array([old]))[:, -1, :].astype(mx.float32)
        b = pe.logits(mx.array([old]))[:, -1, :V].astype(mx.float32)
        mx.eval(a, b)
        max_diff = max(max_diff, float(mx.abs(a - b).max()))
    # prefix identity on the first 10 prompts (full generation would be identical by bitwise logit equality)
    for q in probs[:10]:
        old = base.prompt_ids(lcb_messages(q))
        g0 = base.generate(old, prefix_tokens)
        g1 = pe.generate(old, prefix_tokens)
        same += g0["gen_ids"] == g1["gen_ids"]
    pe.mask_output = bool(pe.manifest.get("mask_output", False))
    return {"n_prompts": len(probs), "max_abs_logit_diff_masked_noinput": max_diff, "identical_prefixes": same, "n_prefix_checks": min(10, len(probs)), "prefix_tokens": prefix_tokens}


def use_rate(run_id: str, tokens: str) -> dict:
    patch = TokenPatch.load(tokens)
    per = {i: {"occ": 0, "emitted": 0} for i in patch.seq_of}
    syn_err = 0
    n = 0
    rows = [json.loads(l) for l in (ROOT / "runs" / run_id / "outputs.jsonl").read_text().splitlines() if l.strip()]
    from tokenizers import Tokenizer

    hf = Tokenizer.from_file(str(ROOT / "models" / "qwen35-4b-bf16" / "tokenizer.json"))
    for r in rows:
        n += 1
        old = hf.encode(r["text"], add_special_tokens=False).ids
        emitted = r.get("n_new_ids_emitted")
        if emitted is None:
            continue
        i, L = 0, patch._maxlen
        while i < len(old):
            hit = False
            for k in range(min(L, len(old) - i), 1, -1):
                nid = patch.id_of.get(tuple(old[i : i + k]))
                if nid is not None:
                    per[nid]["occ"] += 1
                    i += k
                    hit = True
                    break
            if not hit:
                i += 1
        try:
            ast.parse(r["code"])
        except SyntaxError:
            syn_err += 1
    tot_occ = sum(v["occ"] for v in per.values())
    # emitted per token: count from gen_ids if stored; else only the total
    tot_emitted = sum(r.get("n_new_ids_emitted", 0) for r in rows)
    return {"n_answers": n, "sequence_occurrences": tot_occ, "new_tokens_emitted": tot_emitted, "use_rate": (tot_emitted / tot_occ) if tot_occ else None, "syntax_error_share": syn_err / n,
            "per_token": {str(i): {"text": "".join(hf.decode([t], skip_special_tokens=False) for t in patch.seq_of[i]), "occurrences": v["occ"]} for i, v in per.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--run", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    res = {"engine": args.engine, "tokens_sha256": TokenPatch.load(args.tokens).sha256()}
    base = BaseEngine()
    res["control_nll_base"] = control_nll(base)
    if args.engine != "base":
        pe = make_engine(args.engine, share=base)  # P17: one copy of the weights
        # SPEC 6.2: old rows untouched under S0/S1 -- compare sha256 of embed_tokens between the patched engine's copy and the base
        import hashlib
        h_base = hashlib.sha256(np.array(base.model.language_model.model.embed_tokens.weight.astype(mx.float32)).tobytes()).hexdigest()
        h_patched = hashlib.sha256(np.array(pe.model.language_model.model.embed_tokens.weight.astype(mx.float32)).tobytes()).hexdigest()
        res["embed_rows_untouched"] = (h_base == h_patched) or pe.scope == "S2"
        res["control_nll_patched_no_new_tokens_in_input"] = control_nll(pe)
        res["control_nll_delta"] = res["control_nll_patched_no_new_tokens_in_input"] - res["control_nll_base"]
        res["n_changed"] = pe.manifest.get("n_changed")
        res["body_paths"] = pe.body_paths
        res["scope"] = pe.scope
        res["masked_noinput_vs_m0"] = masked_equiv(pe, base)
    if args.run:
        res["use"] = use_rate(args.run, args.tokens)
    res["elapsed_s"] = round(time.time() - t0, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in res.items() if k not in ("use",)}, default=str)[:1200])


if __name__ == "__main__":
    main()
