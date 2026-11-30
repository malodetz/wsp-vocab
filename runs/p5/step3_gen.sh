#!/bin/bash
# P5' step 3 generation test (D31): disabled export of the surviving set (E_in = chosen variant, output rows = reservoir),
# 40 HOLD problems, prefix 2048 greedy tokens (base ids vs merged), continue greedy to 8192; evaluator in the server-free window.
#   bash runs/p5/step3_gen.sh <E_in-variant>
cd "$(dirname "$0")/../.."
V=${1:-E0}; TG=runs/p5/input_gate/tokens_surviving.json; E=models_v2/t3_export/p5_step3_disabled; L=runs/p0_t3/sglang_p5_step3.log
echo "[$(date -u +%FT%TZ)] step3 gen start (variant $V)" >> runs/p5/step3.out
.venv/bin/python tools/rows_t3.py --ids $TG --E_in runs/p5/input_gate/rows_E_in_$V.npz --disable-all --out runs/p5/rows_disabled_step3.npz >> runs/p5/step3.out 2>&1 || { echo "ROWS FAILED" >> runs/p5/step3.out; exit 1; }
.venv/bin/python tools/export_t3.py --out $E --untie --rows runs/p5/rows_disabled_step3.npz >> runs/p5/step3.out 2>&1 || { echo "EXPORT FAILED" >> runs/p5/step3.out; exit 1; }
WSP_SGLANG_START_TIMEOUT=900 bash src/eval/sglang_server.sh start p5_step3 --dspark --skip-tokenizer-init --context-length 32768 --mem-fraction-static 0.85 --model-path $PWD/$E/target --speculative-draft-model-path $PWD/$E/drafter >> runs/p5/step3.out 2>&1 || { echo "SERVER FAILED" >> runs/p5/step3.out; exit 1; }
.venv/bin/python src/eval/prefix_test.py --run-id p5_prefix40 --tokens $TG > runs/p5/step3_prefix.out 2>&1
bash src/eval/sglang_server.sh stop p5_step3 >> runs/p5/step3.out 2>&1
sync
bash src/eval/evaluate.sh $PWD/runs/p5_prefix40/base 8 6 > /dev/null 2>&1
bash src/eval/evaluate.sh $PWD/runs/p5_prefix40/merged 8 6 > /dev/null 2>&1
.venv/bin/python src/eval/prefix_score.py p5_prefix40 >> runs/p5/step3.out 2>&1
echo "[$(date -u +%FT%TZ)] step3 gen done" >> runs/p5/step3.out
