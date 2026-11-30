#!/bin/bash
# P5' step 4: one GPU rung R1' on DEV-EDIT with the surviving set and the chosen construction (D13/D20/D23/D27).
#   bash runs/p5/rung_R1prime.sh <rung-name> <tokens.json> <rows.npz>
cd "$(dirname "$0")/../.."
NAME=$1; TOKENS=$2; ROWS=$3
E=models_v2/t3_export/$NAME; L=runs/p0_t3/sglang_p5_$NAME.log
mkdir -p runs/p5
echo "[$(date -u +%FT%TZ)] rung $NAME start" >> runs/p5/rung.out
.venv/bin/python tools/export_t3.py --out $E --untie --rows $ROWS >> runs/p5/rung.out 2>&1 || { echo "[$(date -u +%FT%TZ)] rung $NAME EXPORT FAILED" >> runs/p5/rung.out; exit 1; }
WSP_SGLANG_START_TIMEOUT=900 bash src/eval/sglang_server.sh start p5_$NAME --dspark --skip-tokenizer-init --context-length 32768 --mem-fraction-static 0.85 --model-path $PWD/$E/target --speculative-draft-model-path $PWD/$E/drafter >> runs/p5/rung.out 2>&1 || { echo "[$(date -u +%FT%TZ)] rung $NAME SERVER FAILED" >> runs/p5/rung.out; exit 1; }
.venv/bin/python src/eval/sglang_run.py --run-id p5_sanity20_$NAME --sanity-20 --batch-1 --max-new-tokens 2048 --patch $TOKENS > runs/p5/sanity_$NAME.out 2>&1
.venv/bin/python src/eval/sglang_run.py --run-id p5_${NAME}_dev_edit --part dev_edit --arm $NAME --max-new-tokens 0 --context 32768 --chunk 32 --server-log $L --patch $TOKENS --output-gate runs/p5/output_gate/output_gate.json > runs/p5/rung_$NAME.out 2>&1
bash src/eval/sglang_server.sh stop p5_$NAME >> runs/p5/rung.out 2>&1
sync
bash src/eval/evaluate.sh p5_${NAME}_dev_edit 8 6 > /dev/null 2>&1
.venv/bin/python src/eval/metrics.py p5_${NAME}_dev_edit lfm2_a0_dev_edit_ctx32k > runs/p5/eval_$NAME.out 2>&1
echo "[$(date -u +%FT%TZ)] rung $NAME done" >> runs/p5/rung.out
