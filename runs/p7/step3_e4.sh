#!/bin/bash
# P7' Step 3 remainder: E4 control run (its export on disk is complete; the exporter process hung in the global sync, P65),
# then the E3 re-run (P64: the exporter looked up 'u' on a bias-only edit).
cd "$(dirname "$0")/../.."
O=runs/p7/step3_rest.out
NAME=E4_control_b3_top64; E=models_v2/t3_export/p7_$NAME; RID=p7_screen_${NAME}_greedy; L=runs/p0_t3/sglang_p7_screen_$NAME.log
echo "[$(date -u +%FT%TZ)] === $NAME (run; export complete)" >> $O
WSP_SGLANG_START_TIMEOUT=900 bash src/eval/sglang_server.sh start p7_screen_$NAME --dspark --context-length 32768 --mem-fraction-static 0.85 --model-path $PWD/$E/target >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] SERVER FAILED" >> $O; exit 1; }
.venv/bin/python src/eval/sglang_run.py --run-id $RID --part select --arm $NAME --qids-file runs/p7/screen_set.json --max-new-tokens 24576 --context 32768 --chunk 32 --server-log $L > runs/p7/step3_${RID}_run.out 2>&1
echo "[$(date -u +%FT%TZ)] E4 generation done; stopping server" >> $O
bash src/eval/sglang_server.sh stop p7_screen_$NAME >> $O 2>&1
bash src/eval/evaluate.sh $RID 8 6 > /dev/null 2>&1
.venv/bin/python src/eval/screen_score.py --run-id $RID >> $O 2>&1
echo "[$(date -u +%FT%TZ)] === E3_bias (rerun after P64)" >> $O
bash runs/p7/step3_arm.sh E3_bias greedy >> $O 2>&1
echo "[$(date -u +%FT%TZ)] REST DONE" >> $O
