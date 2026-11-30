#!/bin/bash
# One ladder rung (D20/D21/D23): export (untied) -> SGLang (skip-tokenizer-init, DSpark, 32k) -> 20-prompt sanity -> DEV-EDIT greedy -> evaluate.
#   bash runs/p4/rung.sh <rung-name> <tokens.json> <rows.npz|none> [extra export args]
cd "$(dirname "$0")/../.."
NAME=$1; TOKENS=$2; ROWS=$3; shift 3
E=models_v2/t3_export/$NAME; L=runs/p0_t3/sglang_p4_$NAME.log
echo "[$(date -u +%FT%TZ)] rung $NAME start" >> runs/p4/ladder.out
if [ "$ROWS" != "none" ]; then .venv/bin/python tools/export_t3.py --out $E --untie --rows $ROWS "$@" >> runs/p4/ladder.out 2>&1; else .venv/bin/python tools/export_t3.py --out $E --untie >> runs/p4/ladder.out 2>&1; fi
WSP_SGLANG_START_TIMEOUT=900 bash src/eval/sglang_server.sh start p4_$NAME --dspark --skip-tokenizer-init --context-length 32768 --mem-fraction-static 0.85 --model-path $PWD/$E/target --speculative-draft-model-path $PWD/$E/drafter >> runs/p4/ladder.out 2>&1 || { echo "[$(date -u +%FT%TZ)] rung $NAME SERVER FAILED" >> runs/p4/ladder.out; exit 1; }
.venv/bin/python src/eval/sglang_run.py --run-id p4_sanity20_$NAME --sanity-20 --batch-1 --max-new-tokens 2048 --patch $TOKENS > runs/p4/sanity_$NAME.out 2>&1
.venv/bin/python src/eval/sglang_run.py --run-id p4_${NAME}_dev_edit --part dev_edit --arm $NAME --max-new-tokens 0 --context 32768 --chunk 32 --server-log $L --patch $TOKENS > runs/p4/rung_$NAME.out 2>&1
bash src/eval/sglang_server.sh stop p4_$NAME >> runs/p4/ladder.out 2>&1
sync
bash src/eval/evaluate.sh p4_${NAME}_dev_edit 8 6 > /dev/null 2>&1
.venv/bin/python src/eval/metrics.py p4_${NAME}_dev_edit lfm2_a0_dev_edit_ctx32k > runs/p4/eval_$NAME.out 2>&1
echo "[$(date -u +%FT%TZ)] rung $NAME done" >> runs/p4/ladder.out
