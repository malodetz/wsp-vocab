#!/bin/bash
# P8' Step 0 (P67): confirm the fixed budget driver (src/eval/budget.py) on DEV-EDIT against the P7' A1b-8192 run
# p7_dev_edit_A1b8192_only (first 20 problems of the part = the old run's first 20 rows). One server on the original
# checkpoints: (a) smoke of the batched driver on 3 problems — gate: cross_check_ok; (b) the 20 problems batched
# (chunks of 32 = the fix); (c) the same 20 with the serial call pattern of the old driver (control for P58).
# Server stopped before the evaluations (P40). Unwrapped (P63): the server is its own jobwrap job.
cd "$(dirname "$0")/../.."
O=runs/p8/step0.out
NAME=p8_step0; L=runs/p0_t3/sglang_$NAME.log
B="--part dev_edit --budget 8192 --context 32768 --server-log $L"
echo "[$(date -u +%FT%TZ)] === step0 start" >> $O
WSP_SGLANG_START_TIMEOUT=900 bash src/eval/sglang_server.sh start $NAME --dspark --context-length 32768 --mem-fraction-static 0.85 >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] SERVER FAILED" >> $O; exit 1; }
.venv/bin/python src/eval/sglang_run.py --run-id p8_step0_smoke3 --limit 3 $B --chunk 32 > runs/p8/step0_smoke3_run.out 2>&1
OK=$(.venv/bin/python -c "import json;m=json.load(open('runs/p8_step0_smoke3/metrics.json'));print('yes' if m['nfe']['cross_check_ok'] else 'no')")
echo "[$(date -u +%FT%TZ)] smoke3 cross_check_ok=$OK" >> $O
if [ "$OK" != yes ]; then bash src/eval/sglang_server.sh stop $NAME >> $O 2>&1; echo "[$(date -u +%FT%TZ)] SMOKE FAILED" >> $O; exit 1; fi
echo "[$(date -u +%FT%TZ)] === b20 batched" >> $O
.venv/bin/python src/eval/sglang_run.py --run-id p8_step0_b20_batched --limit 20 $B --chunk 32 > runs/p8/step0_b20_batched_run.out 2>&1
echo "[$(date -u +%FT%TZ)] === b20 serial" >> $O
.venv/bin/python src/eval/sglang_run.py --run-id p8_step0_b20_serial --limit 20 $B --chunk 32 --budget-mode serial > runs/p8/step0_b20_serial_run.out 2>&1
echo "[$(date -u +%FT%TZ)] generation done; stopping server" >> $O
bash src/eval/sglang_server.sh stop $NAME >> $O 2>&1
sync -f "$PWD" 2>&1 || true   # P65
for R in p8_step0_smoke3 p8_step0_b20_batched p8_step0_b20_serial; do
  echo "[$(date -u +%FT%TZ)] === evaluate $R" >> $O
  bash src/eval/evaluate.sh $R 8 6 > /dev/null 2>&1
  .venv/bin/python src/eval/budget_check.py --run-id $R >> $O 2>&1
done
echo "[$(date -u +%FT%TZ)] STEP0 DONE" >> $O
