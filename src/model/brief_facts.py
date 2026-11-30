"""Verified facts for the editor task brief (SPEC §8.5: substitute only verified values).
   python src/model/brief_facts.py <tokens.json> <init-label>  -> JSON on stdout
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.guard.kernel import describe_environment  # noqa: E402
from src.model.base import D, MODEL_DIR, V  # noqa: E402
from src.tok.patch import TokenPatch  # noqa: E402


def main() -> None:
    tokens, init = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "mean")
    patch = TokenPatch.load(tokens)
    from tokenizers import Tokenizer

    hf = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    texts = ["".join(hf.decode([t], skip_special_tokens=False) for t in patch.seq_of[i]) for i in sorted(patch.seq_of)]
    facts = json.loads((ROOT / "runs" / "e0_facts" / "facts.json").read_text())
    n_params = facts["3.4.1"]["n_params_text_backbone"]
    assert facts["3.4.1"]["embedding_rows_V"] == V and facts["3.4.1"]["hidden_d"] == D and facts["3.4.2"]["logits_equals_h_dot_Et_max_abs_diff_bf16"] == 0.0
    print(json.dumps({
        "model": "Qwen/Qwen3.5-4B (text backbone, bf16, MLX)", "n_params": f"{n_params:,}", "d": D, "V": V, "tied": "tied (logits = h @ E^T, no bias; verified numerically)",
        "m": patch.m, "k_by_token": {str(i): len(s) for i, s in patch.seq_of.items()}, "token_texts": json.dumps(texts, ensure_ascii=False), "environment": describe_environment(os.environ.get("WSP_KERNEL_MODEL", "qwen35")),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
