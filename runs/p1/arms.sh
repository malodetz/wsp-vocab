#!/bin/bash
# P1 arms on DEV-VAL, DSpark on, 32k (sequential; one GPU job). Evaluations run later in a server-free window (P40).
cd "$(dirname "$0")/../.."
L=runs/p0_t3/sglang_a0_ctx32k_a2.log
.venv/bin/python src/eval/sglang_run.py --run-id lfm2_a1a_dev_val_ctx32k --part dev_val --arm A1a --a1a --max-new-tokens 0 --context 32768 --chunk 32 --server-log $L > runs/p1/a1a.out 2>&1
.venv/bin/python src/eval/sglang_run.py --run-id lfm2_a1b4096_dev_val_ctx32k --part dev_val --arm A1b-4096 --budget 4096 --max-new-tokens 0 --context 32768 --chunk 32 --server-log $L > runs/p1/a1b4096.out 2>&1
.venv/bin/python src/eval/sglang_run.py --run-id lfm2_a1b8192_dev_val_ctx32k --part dev_val --arm A1b-8192 --budget 8192 --max-new-tokens 0 --context 32768 --chunk 32 --server-log $L > runs/p1/a1b8192.out 2>&1
echo "[%(date -u +%%FT%%TZ)] arms done" >> runs/p1/arms.out
