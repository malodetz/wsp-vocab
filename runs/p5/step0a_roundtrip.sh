#!/bin/bash
# P5' step 0a: a fully disabled export (all 64 output rows = original reservoir rows; input + Markov rows = R1's) must reproduce
# the untied empty export bit for bit on sanity-20 (greedy, DSpark, batch 1, 2048): runs/p4_sanity20_untied_empty.
cd "$(dirname "$0")/../.."
E=models_v2/t3_export/p5_disabled_test; L=runs/p0_t3/sglang_p5_disabled_test.log
echo "[$(date -u +%FT%TZ)] step0a start" >> runs/p5/step0a.out
.venv/bin/python tools/export_t3.py --out $E --untie --rows runs/p5/rows_disabled_test.npz >> runs/p5/step0a.out 2>&1 || { echo "EXPORT FAILED" >> runs/p5/step0a.out; exit 1; }
WSP_SGLANG_START_TIMEOUT=900 bash src/eval/sglang_server.sh start p5_disabled_test --dspark --skip-tokenizer-init --model-path $PWD/$E/target --speculative-draft-model-path $PWD/$E/drafter >> runs/p5/step0a.out 2>&1 || { echo "SERVER FAILED" >> runs/p5/step0a.out; exit 1; }
.venv/bin/python src/eval/sglang_run.py --run-id p5_sanity20_disabled --sanity-20 --batch-1 --max-new-tokens 2048 > runs/p5/sanity_disabled.out 2>&1
bash src/eval/sglang_server.sh stop p5_disabled_test >> runs/p5/step0a.out 2>&1
.venv/bin/python src/eval/compare_runs.py p4_sanity20_untied_empty p5_sanity20_disabled >> runs/p5/step0a.out 2>&1
.venv/bin/python - >> runs/p5/step0a.out 2>&1 <<'PY'
import json
rows=[json.loads(l) for l in open("runs/p5_sanity20_disabled/outputs.jsonl") if l.strip()]
n_res=sum(1 for r in rows for t in r["gen_ids"] if t>=125018); n_ids=sum(len(r["gen_ids"]) for r in rows)
print(json.dumps({"reservoir_ids_generated": n_res, "generated_ids": n_ids}))
PY
echo "[$(date -u +%FT%TZ)] step0a done" >> runs/p5/step0a.out
