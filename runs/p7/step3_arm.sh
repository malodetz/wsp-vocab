#!/bin/bash
# P7' Step 3 (SPEC §8 amendment 2026-12-11): screening run of one arm on the D43 screen (72 FIT loopers + 72 FIT clean
# non-loopers), cap 24576, A0 config, DSpark, greedy (+ one T=0.2 seed for A0 and the promoted arms, see step3_all.sh).
#   bash runs/p7/step3_arm.sh <arm|A0> [greedy|t02] [--smoke]
# Exports the edit (tied checkpoint, drafter untouched), starts the server on it, runs the screen, stops the server,
# evaluates in the server-free window (P40), labels loops, and writes the D44 check against the A0 screen run.
cd "$(dirname "$0")/../.."
NAME=$1; MODE=${2:-greedy}; SMOKE=${3:-}
CAP=24576; QF=runs/p7/screen_set.json
if [ "$NAME" = A0 ]; then E=""; RID="p7_screen_A0_$MODE"; ARGS=(); LOGN=p7_screen_A0_$MODE
else E=models_v2/t3_export/p7_$NAME; RID="p7_screen_${NAME}_$MODE"; LOGN=p7_screen_$NAME; ARGS=(--model-path $PWD/$E/target); fi
if [ "$MODE" = t02 ]; then TEMP="--temperature 0.2 --seed 0"; else TEMP=""; fi
if [ -n "$SMOKE" ]; then RID="${RID}_smoke"; LOGN="${LOGN}_smoke"; LIMIT="--limit 3"; else LIMIT=""; fi
L=runs/p0_t3/sglang_$LOGN.log; O=runs/p7/step3_$RID.out
echo "[$(date -u +%FT%TZ)] $RID start" >> $O
if [ -n "$E" ]; then
  [ -f $E/export_manifest.json ] || .venv/bin/python tools/edit_export_t3.py --out $E --edit runs/p7/arms/$NAME.json >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] EXPORT FAILED" >> $O; exit 1; }
fi
WSP_SGLANG_START_TIMEOUT=900 bash src/eval/sglang_server.sh start $LOGN --dspark --context-length 32768 --mem-fraction-static 0.85 "${ARGS[@]}" >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] SERVER FAILED" >> $O; exit 1; }
.venv/bin/python src/eval/sglang_run.py --run-id $RID --part select --arm $NAME --qids-file $QF $LIMIT --max-new-tokens $CAP --context 32768 --chunk 32 --server-log $L $TEMP > runs/p7/step3_${RID}_run.out 2>&1
echo "[$(date -u +%FT%TZ)] generation done; stopping server" >> $O
bash src/eval/sglang_server.sh stop $LOGN >> $O 2>&1
sync -f "$PWD" 2>&1 || true   # P65: never a global sync on WSL2 (a stuck 9p flush blocks it for good)
if [ -z "$SMOKE" ]; then
  bash src/eval/evaluate.sh $RID 8 6 > /dev/null 2>&1
  .venv/bin/python src/eval/screen_score.py --run-id $RID >> $O 2>&1
fi
echo "[$(date -u +%FT%TZ)] $RID done" >> $O
