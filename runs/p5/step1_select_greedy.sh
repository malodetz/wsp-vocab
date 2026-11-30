#!/bin/bash
# P5' step 1 (D29): greedy SELECT corpus in the A0 configuration (DSpark, greedy, 32k, per-request cap 32768-prompt-64, chunks of 32),
# original checkpoints, gen_ids stored -> runs/p5_select_greedy/{outputs.jsonl,metrics.json}
cd "$(dirname "$0")/../.."
L=runs/p0_t3/sglang_p5_select_greedy.log
echo "[$(date -u +%FT%TZ)] step1 start" >> runs/p5/step1.out
WSP_SGLANG_START_TIMEOUT=900 bash src/eval/sglang_server.sh start p5_select_greedy --dspark --context-length 32768 --mem-fraction-static 0.85 >> runs/p5/step1.out 2>&1 || { echo "SERVER FAILED" >> runs/p5/step1.out; exit 1; }
.venv/bin/python src/eval/sglang_run.py --run-id p5_select_greedy --part select --arm A0-SELECT --max-new-tokens 0 --context 32768 --chunk 32 --server-log $L > runs/p5/step1_run.out 2>&1
bash src/eval/sglang_server.sh stop p5_select_greedy >> runs/p5/step1.out 2>&1
sync
echo "[$(date -u +%FT%TZ)] step1 done" >> runs/p5/step1.out
