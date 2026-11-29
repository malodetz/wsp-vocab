#!/bin/bash
# Compares our verbatim prompt/extraction port with the stock lcb_runner functions on all 1055 problems.
# NOTE: the stock lcb_runner must be run with CWD = its repo root (it opens few-shot files by relative path).
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
( cd data/lcb_raw/LiveCodeBench && . "$ROOT/.venv_lcb/bin/activate" && python "$ROOT/src/eval/prompt_parity.py" --role stock --out "$ROOT/runs/e0_parity_stock.json" 2>&1 | grep -vE "unauthenticated|HF_TOKEN" | tail -1 )
. .venv/bin/activate && python src/eval/prompt_parity.py --role port --out runs/e0_parity_port.json | tail -1
python - <<'PY'
import json
a=json.load(open("runs/e0_parity_stock.json")); b=json.load(open("runs/e0_parity_port.json"))
assert a["n_problems"]==b["n_problems"]==1055, (a["n_problems"], b["n_problems"])
assert a["messages_sha256"]==b["messages_sha256"], "prompt mismatch"
assert a["extract_codes_sha256"]==b["extract_codes_sha256"], "extraction mismatch"
print("PARITY OK: prompts + extraction identical on", a["n_problems"], "problems and", len(a["extract_codes"]), "extraction cases")
PY
