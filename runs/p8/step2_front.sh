#!/bin/bash
# P8' Step 2 (D52/D55, REPORT §19): one frontier point on DEV-EDIT (150), greedy, DSpark, fixed budget driver (P67), chunks of 32.
#   bash runs/p8/step2_front.sh <A0|arm name> <B> [--part dev_val]        (P8_SMOKE=3: 3-problem smoke with the run id suffixed _smoke, no scoring)
# A0 = original checkpoints (no --model-path); an arm = its export (models_v2/t3_export/p7_<arm> for the P7' arms, p8_<arm> for P8').
# Run id: p8_front_<A0|arm>_b<B>. Time rule (D55): estimated 20 min; `timeout` stops the generation at 40 min (exit 124 -> aborted).
cd "$(dirname "$0")/../.."
NAME=$1; B=$2; PARTOPT="${3:-} ${4:-}"
PART=dev_edit; [[ "$PARTOPT" == *dev_val* ]] && PART=dev_val
SUF=""; [ "$PART" = dev_val ] && SUF="_dev_val"   # DEV-EDIT ids as pre-registered (p8_front_<arm>_b<B>); DEV-VAL runs get a suffix
SMOKE=${P8_SMOKE:-}; [ -n "$SMOKE" ] && SUF="${SUF}_smoke"
if [ "$NAME" = A0 ]; then ARGS=(); RID="p8_front_A0_b$B$SUF"; LOGN="p8_front_A0_b${B}_$PART"
else
  if [ -f models_v2/t3_export/p7_$NAME/export_manifest.json ] || [ -f runs/p7/arms/$NAME.json ]; then E=models_v2/t3_export/p7_$NAME; EF=runs/p7/arms/$NAME.json
  else E=models_v2/t3_export/p8_$NAME; EF=runs/p8/arms/$NAME.json; fi
  RID="p8_front_${NAME}_b$B$SUF"; LOGN="p8_front_${NAME}_b${B}_$PART"; ARGS=(--model-path $PWD/$E/target)
  [ -f $E/export_manifest.json ] || .venv/bin/python tools/edit_export_t3.py --out $E --edit $EF >> runs/p8/step2_$RID.out 2>&1 || { echo "[$(date -u +%FT%TZ)] EXPORT FAILED" >> runs/p8/step2_$RID.out; exit 1; }
fi
L=runs/p0_t3/sglang_$LOGN.log; O=runs/p8/step2_$RID.out
SM=""; [ -n "$SMOKE" ] && SM="--limit $SMOKE"
echo "[$(date -u +%FT%TZ)] $RID part=$PART smoke=[$SMOKE]" >> $O
echo "[$(date -u +%FT%TZ)] $RID start" >> $O
WSP_SGLANG_START_TIMEOUT=900 bash src/eval/sglang_server.sh start $LOGN --dspark --context-length 32768 --mem-fraction-static 0.85 "${ARGS[@]}" >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] SERVER FAILED" >> $O; exit 1; }
timeout --signal=TERM 2400 .venv/bin/python src/eval/sglang_run.py --run-id $RID --part $PART --arm "$NAME+B$B" --budget $B --context 32768 --chunk 32 --server-log $L $SM > runs/p8/step2_${RID}_run.out 2>&1
RC=$?
echo "[$(date -u +%FT%TZ)] generation exit=$RC; stopping server" >> $O
bash src/eval/sglang_server.sh stop $LOGN >> $O 2>&1
sync -f "$PWD" 2>&1 || true   # P65
if [ $RC -eq 124 ]; then echo "[$(date -u +%FT%TZ)] $RID ABORTED (time rule D55: > 40 min)" >> $O; exit 124; fi
bash src/eval/evaluate.sh $RID 8 6 > /dev/null 2>&1
BASE=lfm2_a0_dev_edit_ctx32k; [ "$PART" = dev_val ] && BASE=lfm2_a0_dev_val_ctx32k
.venv/bin/python src/eval/metrics.py $RID $BASE > runs/p8/eval_$RID.out 2>&1
.venv/bin/python src/eval/accept_score.py --run-id $RID >> $O 2>&1
[ "$PART" = dev_edit ] && [ -z "$SMOKE" ] && .venv/bin/python src/eval/frontier_score.py >> $O 2>&1
echo "[$(date -u +%FT%TZ)] $RID done" >> $O
