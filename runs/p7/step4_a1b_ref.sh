#!/bin/bash
# P7' Step 4 (D51): A1b-8192 alone on DEV-EDIT — the paired reference of the combination arm (original checkpoints).
cd "$(dirname "$0")/../.."
O=runs/p7/step4_all.out
RID=p7_dev_edit_A1b8192_only; L=runs/p0_t3/sglang_$RID.log
echo "[$(date -u +%FT%TZ)] === A1b8192 only (D51)" >> $O
WSP_SGLANG_START_TIMEOUT=900 bash src/eval/sglang_server.sh start $RID --dspark --context-length 32768 --mem-fraction-static 0.85 >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] SERVER FAILED" >> $O; exit 1; }
.venv/bin/python src/eval/sglang_run.py --run-id $RID --part dev_edit --arm A1b-8192 --budget 8192 --max-new-tokens 0 --context 32768 --chunk 32 --server-log $L > runs/p7/step4_${RID}_run.out 2>&1
echo "[$(date -u +%FT%TZ)] generation done; stopping server" >> $O
bash src/eval/sglang_server.sh stop $RID >> $O 2>&1
bash src/eval/evaluate.sh $RID 8 6 > /dev/null 2>&1
.venv/bin/python src/eval/metrics.py $RID lfm2_a0_dev_edit_ctx32k > runs/p7/eval_$RID.out 2>&1
.venv/bin/python src/eval/accept_score.py --run-id $RID >> $O 2>&1
echo "[$(date -u +%FT%TZ)] $RID done" >> $O
