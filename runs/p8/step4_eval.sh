#!/bin/bash
# P8' Step 4 (D57, REPORT §19): evaluate an editor's submitted edit exactly like E* — DEV-EDIT (150) at budget B* (stage 1), then,
# if requested, its own full screen (144, cap 24576; stage 2) for comparability with the Step 1 arms.
#   bash runs/p8/step4_session.sh ... ; bash runs/p8/step4_eval.sh <session id> <B*> [--screen]
# Time rule: a DEV-EDIT budget run is estimated at 20 min (abort at 40), a screen at 30 min (abort at 60).
# P8_SMOKE=3: smoke of the whole chain on 3 DEV-EDIT problems (run id suffixed _smoke; no screen stage).
cd "$(dirname "$0")/../.."
SES=$1; B=$2; SCR=${3:-}
SMOKE=${P8_SMOKE:-}; SM=""; SS=""; [ -n "$SMOKE" ] && { SM="--limit $SMOKE"; SS="_smoke"; }
E=models_v2/t3_export/ed_${SES}; O=runs/p8/step4_eval_${SES}.out
[ -f sessions/$SES/patch/manifest.json ] || { echo "[$(date -u +%FT%TZ)] no submitted patch in sessions/$SES" >> $O; exit 1; }
[ -f $E/export_manifest.json ] || .venv/bin/python tools/body_export_t3.py --out $E --patch sessions/$SES/patch >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] EXPORT FAILED" >> $O; exit 1; }
run_point() {  # <part> <rid> <extra sglang_run args...> <timeout>
  local PART=$1 RID=$2 TO=$3; shift 3
  local L=runs/p0_t3/sglang_$RID.log
  echo "[$(date -u +%FT%TZ)] $RID start" >> $O
  WSP_SGLANG_START_TIMEOUT=900 bash src/eval/sglang_server.sh start $RID --dspark --context-length 32768 --mem-fraction-static 0.85 --model-path $PWD/$E/target >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] SERVER FAILED" >> $O; return 1; }
  timeout --signal=TERM $TO .venv/bin/python src/eval/sglang_run.py --run-id $RID --part $PART "$@" --context 32768 --chunk 32 --server-log $L $SM > runs/p8/step4_${RID}_run.out 2>&1
  local RC=$?
  echo "[$(date -u +%FT%TZ)] $RID generation exit=$RC; stopping server" >> $O
  bash src/eval/sglang_server.sh stop $RID >> $O 2>&1
  sync -f "$PWD" 2>&1 || true   # P65
  [ $RC -eq 0 ] || { echo "[$(date -u +%FT%TZ)] $RID ABORTED/FAILED (exit $RC)" >> $O; return $RC; }
  bash src/eval/evaluate.sh $RID 8 6 > /dev/null 2>&1
}
RID="p8_front_ed_${SES}_b$B$SS"
run_point dev_edit $RID 2400 --arm "ed-$SES+B$B" --budget $B && {
  .venv/bin/python src/eval/metrics.py $RID lfm2_a0_dev_edit_ctx32k > runs/p8/eval_$RID.out 2>&1
  .venv/bin/python src/eval/accept_score.py --run-id $RID >> $O 2>&1
  .venv/bin/python src/eval/step4_score.py --run-id $RID --b $B >> $O 2>&1
}
RC1=$?
if [ -n "$SCR" ] && [ -z "$SMOKE" ]; then
  SRID="p8_screen_ed_${SES}_greedy"
  run_point select $SRID 3600 --arm "ed-$SES" --qids-file runs/p7/screen_set.json --max-new-tokens 24576
  .venv/bin/python src/eval/screen_score.py --run-id $SRID >> $O 2>&1
fi
echo "[$(date -u +%FT%TZ)] STEP4 EVAL DONE rc=$RC1" >> $O
