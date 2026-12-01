#!/bin/bash
# P5b' step 2 (D36): round trace under DSpark — one greedy SGLang run over the 106 HOLD problems in the A0 configuration with
# --stream-interval 1 and the scheduler's per-round record (SGLANG_DSPARK_DEBUG_DUMP=reqs). Smoke on 3 HOLD prompts end-to-end
# (run + analyze) first; the smoke's scheduler records are cleared before the full run.
#   bash runs/p5b/step2_round_trace.sh
cd "$(dirname "$0")/../.."
L=runs/p0_t3/sglang_p5b_roundtrace.log; O=runs/p5b/step2.out
export SGLANG_DSPARK_DEBUG_DUMP=reqs
echo "[$(date -u +%FT%TZ)] step2 start (SGLANG_DSPARK_DEBUG_DUMP=$SGLANG_DSPARK_DEBUG_DUMP)" >> $O
WSP_SGLANG_START_TIMEOUT=900 bash src/eval/sglang_server.sh start p5b_roundtrace --dspark --context-length 32768 --mem-fraction-static 0.85  --stream-interval 1 --incremental-streaming-output >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] SERVER FAILED" >> $O; exit 1; }
.venv/bin/python src/eval/round_trace.py run --run-id p5b_roundtrace_smoke --smoke 3 --server-log $L >> $O 2>&1
.venv/bin/python src/eval/round_trace.py analyze --run-id p5b_roundtrace_smoke >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] SMOKE ANALYZE FAILED" >> $O; }
curl -s -X POST http://127.0.0.1:30000/set_internal_state -H "Content-Type: application/json" -d '{"server_args": {"dspark_clear_info_records": true}}' >> $O 2>&1; echo >> $O
echo "[$(date -u +%FT%TZ)] smoke done; full run" >> $O
.venv/bin/python src/eval/round_trace.py run --run-id p5b_roundtrace --server-log $L >> $O 2>&1
echo "[$(date -u +%FT%TZ)] full run done; stopping server" >> $O
bash src/eval/sglang_server.sh stop p5b_roundtrace >> $O 2>&1
.venv/bin/python src/eval/round_trace.py analyze --run-id p5b_roundtrace >> $O 2>&1
sync
echo "[$(date -u +%FT%TZ)] step2 done" >> $O
