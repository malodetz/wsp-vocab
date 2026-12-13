#!/bin/bash
# P8' Step 1 (D53, REPORT §19): one P8' screening arm on the D43 screen (runs/p7/screen_set.json), cap 24576, greedy, DSpark —
# the P7' Step 3 procedure (runs/p7/step3_arm.sh) with the P8' arm/export/run paths.
#   bash runs/p8/step1_arm.sh <arm> [--smoke]        (--smoke: 3 problems, no evaluation — the end-to-end smoke of export → server → run)
# Time rule (D53): a screening run is estimated at 30 min; `timeout` stops it at 60 min (exit 124 -> recorded as aborted).
cd "$(dirname "$0")/../.."
NAME=$1; SMOKE=${2:-}
CAP=24576; QF=runs/p7/screen_set.json
E=models_v2/t3_export/p8_$NAME; ARGS=(--model-path $PWD/$E/target)
if [ -n "$SMOKE" ]; then RID="p8_screen_${NAME}_greedy_smoke"; LOGN="p8_screen_${NAME}_smoke"; LIMIT="--limit 3"; TMO=1200; else RID="p8_screen_${NAME}_greedy"; LOGN="p8_screen_$NAME"; LIMIT=""; TMO=3600; fi
L=runs/p0_t3/sglang_$LOGN.log; O=runs/p8/step1_$RID.out
echo "[$(date -u +%FT%TZ)] $RID start" >> $O
[ -f $E/export_manifest.json ] || .venv/bin/python tools/edit_export_t3.py --out $E --edit runs/p8/arms/$NAME.json >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] EXPORT FAILED" >> $O; exit 1; }
WSP_SGLANG_START_TIMEOUT=900 bash src/eval/sglang_server.sh start $LOGN --dspark --context-length 32768 --mem-fraction-static 0.85 "${ARGS[@]}" >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] SERVER FAILED" >> $O; exit 1; }
timeout --signal=TERM $TMO .venv/bin/python src/eval/sglang_run.py --run-id $RID --part select --arm $NAME --qids-file $QF $LIMIT --max-new-tokens $CAP --context 32768 --chunk 32 --server-log $L > runs/p8/step1_${RID}_run.out 2>&1
RC=$?
echo "[$(date -u +%FT%TZ)] generation exit=$RC; stopping server" >> $O
bash src/eval/sglang_server.sh stop $LOGN >> $O 2>&1
sync -f "$PWD" 2>&1 || true   # P65: never a global sync on WSL2
if [ $RC -eq 124 ]; then echo "[$(date -u +%FT%TZ)] $RID ABORTED (time rule D53: > 60 min)" >> $O; exit 124; fi
if [ -z "$SMOKE" ]; then
  bash src/eval/evaluate.sh $RID 8 6 > /dev/null 2>&1
  .venv/bin/python src/eval/screen_score.py --run-id $RID >> $O 2>&1
fi
echo "[$(date -u +%FT%TZ)] $RID done" >> $O
