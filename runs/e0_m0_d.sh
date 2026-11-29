#!/bin/bash
# GPU queue (E0.6/E0.7): wait for the running m0_select, then M0 TEST (gate E0.7), then M0 DEV-EDIT.
cd $WSP_ROOT && . .venv/bin/activate
while pgrep -f "runner.py --run-id m0_select" > /dev/null; do sleep 60; done
echo "$(date -u +%FT%TZ) m0_select finished" >> runs/e0_m0_driver.log
for part in test dev_edit; do
  python src/eval/runner.py --run-id m0_$part --arm M0 --engine base --part $part --max-old-tokens 4096 >> runs/e0_m0_driver.log 2>&1
  echo "$(date -u +%FT%TZ) finished m0_$part exit=$?" >> runs/e0_m0_driver.log
  if [ -f runs/m0_$part/custom_outputs.json ]; then bash src/eval/evaluate.sh m0_$part 12 6 >> runs/e0_m0_driver.log 2>&1 && . .venv/bin/activate && python src/eval/metrics.py m0_$part >> runs/e0_m0_driver.log 2>&1; fi
done
echo "$(date -u +%FT%TZ) ALL_DONE" >> runs/e0_m0_driver.log
