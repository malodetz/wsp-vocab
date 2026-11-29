#!/bin/bash
# E1 + E2 gates once M0 SELECT exists: real token selection (SPEC 5.3), full-scale tokenizer tests (5.4) on all
# four sets, saving potential by actual re-tokenisation on DEV-VAL (E1), CODE-AUX completed with M0 SELECT answers.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"; . .venv/bin/activate
LOG=runs/e1_pipeline.log; echo "[$(date -u +%FT%TZ)] E1 pipeline start" | tee -a $LOG
test -f runs/m0_select/metrics.json || { echo "m0_select not finished"; exit 1; }
# CODE-AUX = stdlib + M0 SELECT answers (SPEC 4)
python - <<'PY' | tee -a runs/e1_pipeline.log
import json
aux=[json.loads(l) for l in open("data/code_aux_stdlib.jsonl") if l.strip()]
for l in open("runs/m0_select/outputs.jsonl"):
    if l.strip():
        r=json.loads(l); aux.append({"id": f"m0_select:{r['question_id']}", "text": r["text"]})
with open("data/code_aux.jsonl","w") as f:
    for a in aux: f.write(json.dumps(a, ensure_ascii=False)+"\n")
import hashlib, os; print("CODE-AUX:", len(aux), "docs,", os.path.getsize("data/code_aux.jsonl")/1e6, "MB, sha256", hashlib.sha256(open("data/code_aux.jsonl","rb").read()).hexdigest())
PY
python -u src/tok/select.py --answers runs/m0_select/outputs.jsonl --aux data/code_aux.jsonl --out runs/e1_select --max-picks 128 2>&1 | tee -a $LOG | tail -25
# TS-std = the highest-G standard-library expressions: a separate overlap-aware selection inside the std family (SPEC 5.3)
python -u src/tok/select.py --answers runs/m0_select/outputs.jsonl --aux data/code_aux.jsonl --out runs/e1_select_std --max-picks 32 --only-std 2>&1 | tee -a $LOG | grep -E "pick|TS-std" | tail -12
rm -rf runs/e1_select/TS-std-8 runs/e1_select/TS-std-32 && cp -R runs/e1_select_std/TS-std-8 runs/e1_select_std/TS-std-32 runs/e1_select/
python src/tok/tok_tests.py --sets runs/e1_select/TS-std-8 runs/e1_select/TS-std-32 runs/e1_select/TS-gain-32 runs/e1_select/TS-gain-128 --out runs/e2_tok_tests 2>&1 | tee -a $LOG | grep -E "passed|ALL|FAIL|saving by corpus"
python src/eval/saving.py --sets runs/e1_select/TS-std-8 runs/e1_select/TS-std-32 runs/e1_select/TS-gain-32 runs/e1_select/TS-gain-128 --out runs/e1_saving 2>&1 | tee -a $LOG | tail -8
echo "[$(date -u +%FT%TZ)] E1 pipeline done" | tee -a $LOG
