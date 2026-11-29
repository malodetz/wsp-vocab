"""P0' step 2 (SPEC §8 amendment 2026-11-29): tokenizer and reservoir facts for the T3 testbed.

  .venv/bin/python tools/t3_facts.py            -> runs/p0_t3/facts.json

Model-free (tokenizer.json + safetensors row slices; no forward). Checks:
  * vocabulary: BPE vocab, added tokens (count, max id), rows that map to no token, the DSpark mask token
  * the <|img_row_N_col_N|> tokens: ids, special flag, whether the tokenizer can produce them
  * row norms (L2, fp32) of embed_tokens and of the drafter's markov_w1/markov_w2 for the no-token rows and the img
    tokens, next to trained rows (random sample) and the added tokens
  * whether any id >= FIRST_NO_TOKEN_ROW or any img id occurs in LCB prompts (SELECT + DEV-EDIT), the stored M0 answers
    on those parts, CODE-AUX, the chat template; TEST and DEV-VAL are not read.
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
REPOS = json.loads((ROOT / "runs" / "p0_t3_repos.json").read_text())
TARGET = Path(REPOS["LiquidAI/LFM2.5-2.6B"]["path"])
DRAFTER = Path(REPOS["LiquidAI/LFM2.5-2.6B-DSpark"]["path"])
MASK_ID = 125017
OUT = ROOT / "runs" / "p0_t3"
OUT.mkdir(parents=True, exist_ok=True)


def rows_l2(path: Path, key: str, ids: list[int]) -> np.ndarray:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        t = f.get_slice(key)[ids]  # (n, d) bf16
    return np.sqrt((t.float().numpy() ** 2).sum(axis=1))


def stats(x: np.ndarray) -> dict:
    return {"n": int(x.size), "mean": round(float(x.mean()), 4), "median": round(float(np.median(x)), 4), "min": round(float(x.min()), 4), "max": round(float(x.max()), 4)} if x.size else {"n": 0}


def main() -> None:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(TARGET / "tokenizer.json"))
    vocab = tok.get_vocab()  # token -> id (BPE + added)
    ids = sorted(vocab.values())
    tc = json.loads((TARGET / "tokenizer_config.json").read_text())
    added = {int(k): {"content": v.content, "special": v.special} for k, v in tok.get_added_tokens_decoder().items()}  # tokenizer.json added_tokens
    added_ids = sorted(added)
    cfg = json.loads((TARGET / "config.json").read_text())
    V = cfg["vocab_size"]
    bpe_ids = [i for i in ids if i not in added]
    img = sorted(i for i in added if re.fullmatch(r"<\|img_row_\d+_col_\d+\|>", added[i]["content"]))
    no_token = [i for i in range(max(ids) + 1, V)]
    facts = {
        "model_vocab_rows": V, "tokenizer_entries": len(ids), "bpe_vocab_size": len(bpe_ids), "max_bpe_id": max(bpe_ids), "min_bpe_id": min(bpe_ids),
        "added_tokens": len(added_ids), "max_added_id": max(added_ids), "min_added_id": min(added_ids), "max_token_id": max(ids),
        "rows_without_token": {"first": min(no_token), "last": max(no_token), "count": len(no_token), "contiguous": no_token == list(range(min(no_token), max(no_token) + 1))},
        "dspark_mask_token_id": MASK_ID, "mask_is_no_token_row": MASK_ID in no_token,
        "reservoir_rows_excluding_mask": {"first": MASK_ID + 1, "last": max(no_token), "count": len([i for i in no_token if i != MASK_ID])},
        "img_tokens": {"count": len(img), "first_id": min(img) if img else None, "last_id": max(img) if img else None, "all_special": all(added[i]["special"] for i in img) if img else None,
                       "all_added": all(i in added for i in img) if img else None, "content_example": added[img[0]]["content"] if img else None,
                       "literal_encode_yields_id": (tok.encode(added[img[0]]["content"], add_special_tokens=False).ids == [img[0]]) if img else None},
        "special_added_tokens": sorted(i for i in added_ids if added[i]["special"]), "eos": cfg["eos_token_id"], "bos": cfg["bos_token_id"], "pad": cfg["pad_token_id"],
        "tie_word_embeddings": cfg["tie_word_embeddings"], "layer_types": {k: cfg["layer_types"].count(k) for k in set(cfg["layer_types"])},
    }
    # which ids can the tokenizer produce at all? (ids >= max_token_id+1 are unreachable by construction)
    facts["max_producible_id"] = max(ids)
    # ---- row norms
    rng = random.Random(0)
    trained_sample = sorted(rng.sample(bpe_ids, 2000))
    reservoir = [i for i in no_token if i != MASK_ID]
    emb_shards = sorted(p for p in TARGET.glob("model-*.safetensors"))
    idx = json.loads((TARGET / "model.safetensors.index.json").read_text())["weight_map"]
    emb_path = next(p for p in emb_shards if idx["model.embed_tokens.weight"] == p.name)
    norms = {}
    for name, path, key in (("embed_tokens", emb_path, "model.embed_tokens.weight"), ("markov_w1", DRAFTER / "model.safetensors", "markov_head.markov_w1.weight"), ("markov_w2", DRAFTER / "model.safetensors", "markov_head.markov_w2.weight")):
        norms[name] = {
            "trained_rows_sample": stats(rows_l2(path, key, trained_sample)),
            "added_tokens": stats(rows_l2(path, key, added_ids)),
            "img_tokens": stats(rows_l2(path, key, img)),
            "reservoir_rows": stats(rows_l2(path, key, reservoir)),
            "mask_token_row": [round(float(x), 4) for x in rows_l2(path, key, [MASK_ID])],
        }
        # padding rows are often near-identical: pairwise distance of a few reservoir rows vs trained rows
        with safe_open(str(path), framework="pt", device="cpu") as f:
            r = f.get_slice(key)[reservoir[:64]].float().numpy()
            t = f.get_slice(key)[trained_sample[:64]].float().numpy()
        def nn_d(a, b):
            d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)); return d  # noqa: E702
        dr = np.sqrt(((r[:, None, :] - r[None, :, :]) ** 2).sum(-1)); np.fill_diagonal(dr, np.inf)
        norms[name]["reservoir_pairwise_dist"] = stats(dr.min(axis=1))
        norms[name]["reservoir_to_trained_nn_dist"] = stats(nn_d(r, t).min(axis=1))
    facts["row_norms_L2_fp32"] = norms
    # ---- occurrence in LCB text (SELECT + DEV-EDIT prompts, stored M0 answers on those parts, CODE-AUX, chat template)
    watch = set(no_token) | set(img)
    occ = {"prompts_select_dev_edit": 0, "m0_answers_select_dev_edit": 0, "code_aux_files": 0, "chat_template_ids": 0}
    n_texts = 0
    for part in ("select", "dev_edit"):
        for line in (ROOT / "data" / part / "problems.jsonl").read_text().splitlines():
            if line.strip():
                q = json.loads(line)
                e = tok.encode(q["question_content"] + "\n" + (q.get("starter_code") or ""), add_special_tokens=False).ids
                occ["prompts_select_dev_edit"] += sum(1 for i in e if i in watch); n_texts += 1
        p = ROOT / "runs" / f"m0_{part}" / "outputs.jsonl"
        if p.exists():
            for line in p.read_text().splitlines():
                if line.strip():
                    e = tok.encode(json.loads(line)["text"], add_special_tokens=False).ids
                    occ["m0_answers_select_dev_edit"] += sum(1 for i in e if i in watch)
    for line in (ROOT / "data" / "code_aux.jsonl").read_text().splitlines():
        if line.strip():
            e = tok.encode(json.loads(line)["text"], add_special_tokens=False).ids
            occ["code_aux_files"] += sum(1 for i in e if i in watch)
    tpl = (TARGET / "chat_template.jinja").read_text()
    occ["chat_template_ids"] = sum(1 for i in tok.encode(tpl, add_special_tokens=False).ids if i in watch)
    occ["img_literal_in_chat_template"] = "img_row" in tpl
    occ["n_prompts"] = n_texts
    facts["occurrences_of_no_token_or_img_ids"] = occ
    # ---- Qwen3.5-4B reservoir for comparison (v1 facts)
    facts["qwen35_4b_reservoir_rows"] = 250
    facts["reservoir_ratio_vs_qwen"] = round(facts["reservoir_rows_excluding_mask"]["count"] / 250, 2)
    (OUT / "facts.json").write_text(json.dumps(facts, indent=1))
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()
