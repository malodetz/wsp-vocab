#!/bin/bash
# P8' Step 4 (D57, REPORT §19): the screen check of an S2 loop-edit editor session — ORCHESTRATOR SIDE (called by
# ext/wsp-editor/editor.ts when the kernel returns pending_eval; the editor's sandbox cannot start a server).
#   bash tools/loop_screen.sh <session id> <check_dir>
# <check_dir>/patch (loop_kernel.write_patch) -> tools/body_export_t3.py -> SGLang + DSpark on the export (its own jobwrap
# job = the only GPU job) -> runs/p8/editor_screen.json (48 SELECT-FIT problems, cap 24576, greedy) -> server stopped ->
# stock evaluator (server-free window, P40) -> src/eval/editor_screen_score.py -> <check_dir>/screen_score.json.
# Always writes screen_score.json (ok:false with the error when something fails) so the kernel can answer eval_screen.
# The export (5.6 GB) is deleted after the check; the run directory (runs/<rid>) and the patch copy stay.
cd "$(dirname "$0")/.."
SES=$1; CD=$2; O=$CD/screen.out
fail() { echo "[$(date -u +%FT%TZ)] $1" >> $O; .venv/bin/python -c "import json,sys; json.dump({'ok': False, 'error': sys.argv[1]}, open(sys.argv[2], 'w'), indent=1)" "$1" "$CD/screen_score.json"; exit 1; }
mkdir -p "$CD"; echo "[$(date -u +%FT%TZ)] === loop_screen $SES $(basename $CD)" >> $O
[ -f "$CD/patch/manifest.json" ] && [ -f "$CD/patch/body_deltas.safetensors" ] || fail "no patch in the check dir"
NAME=ed_$(basename "$CD"); E=models_v2/t3_export/${SES}_${NAME}; RID=${SES}_${NAME}; L=runs/p0_t3/sglang_$RID.log
.venv/bin/python tools/body_export_t3.py --out $E --patch $CD/patch >> $O 2>&1 || fail "export failed"
WSP_SGLANG_START_TIMEOUT=900 bash src/eval/sglang_server.sh start $RID --dspark --context-length 32768 --mem-fraction-static 0.85 --model-path $PWD/$E/target >> $O 2>&1 || { rm -rf $E; fail "server failed"; }
timeout --signal=TERM 2400 .venv/bin/python src/eval/sglang_run.py --run-id $RID --part select --arm $NAME --qids-file runs/p8/editor_screen.json --max-new-tokens 24576 --context 32768 --chunk 16 --server-log $L > $CD/run.out 2>&1
RC=$?
echo "[$(date -u +%FT%TZ)] generation exit=$RC; stopping server" >> $O
bash src/eval/sglang_server.sh stop $RID >> $O 2>&1
sync -f "$PWD" 2>&1 || true   # P65
rm -rf $E
[ $RC -eq 0 ] || fail "generation failed (exit $RC)"
bash src/eval/evaluate.sh $RID 8 6 > /dev/null 2>&1
.venv/bin/python src/eval/editor_screen_score.py score --run-id $RID --out $CD/screen_score.json >> $O 2>&1 || fail "scoring failed"
.venv/bin/python -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get('ok') else 1)" "$CD/screen_score.json" || fail "incomplete screen run"
echo "[$(date -u +%FT%TZ)] === done: $(tr -d '\n ' < $CD/screen_score.json | cut -c1-400)" >> $O
