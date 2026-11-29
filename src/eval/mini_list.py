"""A24 (amendment v1.4): fixed MINI list = 15 DEV-EDIT problems where M0 ended with eos within 1,024 old tokens and whose
M0 answer contains at least one of the TS-std-8 sequences (token-level). Fixed once -> runs/mini_list.json.
   python src/eval/mini_list.py
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.tok.patch import TokenPatch

def main():
    patch = TokenPatch.load(ROOT / "runs/e1_select/TS-std-8/tokens.json")
    rows = [json.loads(l) for l in (ROOT / "runs/m0_dev_edit/outputs.jsonl").read_text().splitlines() if l.strip()]
    from tokenizers import Tokenizer
    hf = Tokenizer.from_file(str(ROOT / "models/qwen35-4b-bf16/tokenizer.json"))
    chosen = []
    for r in rows:
        if r["finish"] != "eos" or r["out_tokens"] > 1024:
            continue
        ids = hf.encode(r["text"], add_special_tokens=False).ids
        occ = [(i, k) for i in range(len(ids)) for k in (2, 3, 4) if tuple(ids[i:i + k]) in patch.id_of]
        if occ:
            chosen.append({"question_id": r["question_id"], "out_tokens": r["out_tokens"], "n_occurrences": sum(1 for _ in occ), "tokens": sorted({patch.id_of[tuple(ids[i:i+k])] for i, k in occ})})
        if len(chosen) >= 15:
            break
    out = {"rule": "DEV-EDIT, M0 finish=eos, out_tokens<=1024, answer contains >=1 of the 8 sequences (token level); first 15 in DEV-EDIT order", "n": len(chosen), "question_ids": [c["question_id"] for c in chosen], "problems": chosen}
    (ROOT / "runs/mini_list.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"n": len(chosen), "question_ids": out["question_ids"]}))

if __name__ == "__main__":
    main()
