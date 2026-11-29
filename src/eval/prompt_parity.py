"""Parity check between our verbatim port (src/eval/prompts.py) and the stock lcb_runner functions.

Run from tests/test_prompt_parity.sh, which executes this file in BOTH venvs and compares hashes.
  --role stock   : run in .venv_lcb (has lcb_runner) -> writes a JSON of sha256 digests
  --role port    : run in .venv      (has src.eval.prompts) -> writes the same digests
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so that 'src.*' imports work when run as a script from any CWD
PARTS = ["select", "dev_edit", "dev_val", "test"]


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["stock", "port"], required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    problems = [json.loads(l) for p in PARTS for l in (ROOT / "data" / p / "problems.jsonl").read_text().splitlines() if l.strip()]
    speed = [json.loads(l) for l in (ROOT / "runs" / "e0_speed" / "outputs.jsonl").read_text().splitlines() if l.strip()]
    texts = [r["text"] for r in speed] + ["no fences here", "```python\nx=1\n```\ntrailing\n```python\ny=2\n```", "```", "a\n```\nb\n```\nc"]
    result = {}
    if args.role == "stock":
        from lcb_runner.lm_styles import LMStyle
        from lcb_runner.prompts.code_generation import format_prompt_generation
        from lcb_runner.utils.extraction_utils import extract_code
        from lcb_runner.benchmarks.code_generation import CodeGenerationProblem
        import dataclasses
        names = {f.name for f in dataclasses.fields(CodeGenerationProblem)}
        def to_json_str(v, default):
            if v is None or v == "":
                return default
            if isinstance(v, str):
                try:
                    json.loads(v); return v
                except Exception:
                    import ast
                    return json.dumps(ast.literal_eval(v))
            return json.dumps(v)
        def to_problem(p):
            kw = {k: v for k, v in p.items() if k in names}
            kw["public_test_cases"] = to_json_str(kw.get("public_test_cases"), "[]")
            kw["private_test_cases"] = to_json_str(kw.get("private_test_cases"), "[]")
            kw["metadata"] = to_json_str(kw.get("metadata"), "{}")
            return CodeGenerationProblem(**kw)
        msgs = [format_prompt_generation(to_problem(p), LMStyle.OpenAIChat) for p in problems]
        codes = [extract_code(t, LMStyle.OpenAIChat) for t in texts]
    else:
        from src.eval.prompts import extract_code_openai_chat, lcb_messages
        msgs = [lcb_messages(p) for p in problems]
        codes = [extract_code_openai_chat(t) for t in texts]
    result["n_problems"] = len(problems)
    result["messages_sha256"] = digest(msgs)
    result["extract_codes_sha256"] = digest(codes)
    result["extract_codes"] = codes
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(args.role, {k: v for k, v in result.items() if k != "extract_codes"})


if __name__ == "__main__":
    main()
