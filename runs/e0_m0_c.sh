#!/bin/bash
# E0.6 (reordered): wait for the running dev_val redo, then SELECT first (critical path for E1), then DEV-EDIT.
cd $WSP_ROOT && . .venv/bin/activate
while pgrep -f "runner.py --run-id m0_dev_val" > /dev/null; do sleep 30; done
echo "$(date -u +%FT%TZ) m0_dev_val finished" >> runs/e0_m0_driver.log
for part in select dev_edit; do
  python src/eval/runner.py --run-id m0_$part --engine base --part $part --max-old-tokens 4096 >> runs/e0_m0_driver.log 2>&1
  echo "$(date -u +%FT%TZ) finished m0_$part exit=$?" >> runs/e0_m0_driver.log
done
echo "$(date -u +%FT%TZ) ALL_DONE" >> runs/e0_m0_driver.log
