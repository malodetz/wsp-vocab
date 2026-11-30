"""Shared pieces of the P5' offline gates (SPEC §8 amendment 2026-12-01): the greedy SELECT corpus, the FIT/HOLD split (D29),
and the torch engine handle. Orchestrator-side code (no guard stubs here; closed-form solvers are reference arms only)."""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SPLIT_SEED = 20261201          # D29
FIT_FRACTION = 0.70
T3_EOS_ID = 124_900


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_select_greedy(run_dir: Path) -> list[dict]:
    """Docs of the greedy SELECT run: prompt ids (chat template of the pinned tokenizer, same call as sglang_run.py) + gen_ids.
    Every doc: {'qid', 'ids' (prompt + generated [+ EOS]), 'prompt_len', 'n_gen', 'finish', 'text'}."""
    from transformers import AutoTokenizer

    from src.eval.prompts import lcb_messages
    from src.model.base import t3_model_dir

    tok = AutoTokenizer.from_pretrained(t3_model_dir())
    probs = {json.loads(l)["question_id"]: json.loads(l) for l in (ROOT / "data" / "select" / "problems.jsonl").read_text().splitlines() if l.strip()}
    docs = []
    for l in (run_dir / "outputs.jsonl").read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        assert r.get("gen_ids"), f"{r['question_id']} has no gen_ids (run made before P4')"
        pids = [int(i) for i in tok.apply_chat_template(lcb_messages(probs[r["question_id"]]), add_generation_prompt=True, tokenize=True, return_dict=False)]
        assert len(pids) == r["prompt_tokens"], (r["question_id"], len(pids), r["prompt_tokens"])
        gen = [int(t) for t in r["gen_ids"]]
        if r["finish"] == "eos" and (not gen or gen[-1] != T3_EOS_ID):
            gen.append(T3_EOS_ID)  # the engine counts the EOS as committed; output_ids may or may not include it
        docs.append({"qid": r["question_id"], "ids": pids + gen, "prompt_len": len(pids), "n_gen": len(gen), "finish": r["finish"], "text": r["text"]})
    docs.sort(key=lambda d: d["qid"])
    return docs


def make_split(qids: list[str], seed: int = SPLIT_SEED, fit_fraction: float = FIT_FRACTION) -> dict:
    """D29: random.Random(seed).shuffle(sorted question_ids); FIT = first floor(fit_fraction * n), HOLD = rest."""
    q = sorted(qids)
    random.Random(seed).shuffle(q)
    n_fit = int(fit_fraction * len(q))
    return {"seed": seed, "fit_fraction": fit_fraction, "order": q, "FIT": sorted(q[:n_fit]), "HOLD": sorted(q[n_fit:]), "rule": "random.Random(seed).shuffle(sorted(question_ids)); FIT = first floor(fit_fraction * n), HOLD = rest"}


def write_split(docs: list[dict], out: Path, corpus_run: str | None = None) -> dict:
    """D29 split of the greedy SELECT corpus; written once (runs/p5/split.json) and never changed."""
    sp = make_split([d["qid"] for d in docs])
    fit = set(sp["FIT"])
    sp["corpus"] = {"run": corpus_run, "n_docs": len(docs), "tokens_total": sum(len(d["ids"]) for d in docs), "gen_tokens_total": sum(d["n_gen"] for d in docs),
                    "gen_tokens_FIT": sum(d["n_gen"] for d in docs if d["qid"] in fit), "gen_tokens_HOLD": sum(d["n_gen"] for d in docs if d["qid"] not in fit)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sp, indent=1))
    return sp


def load_split(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def engine():
    """The torch base engine of T3 (one model copy per process)."""
    from src.model.base import BaseEngine, t3_model_dir

    return BaseEngine(t3_model_dir())


def bf16_to_u16(t) -> "np.ndarray":
    """bf16 torch tensor -> uint16 bit pattern (numpy has no bf16)."""
    return t.view(torch.uint16).cpu().numpy()
