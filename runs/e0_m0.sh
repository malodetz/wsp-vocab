#!/bin/bash
# E0.6: M0 on the three development parts, sequentially, resumable.
cd $WSP_ROOT && . .venv/bin/activate
for part in dev_val dev_edit select; do
  python src/eval/runner.py --run-id m0_$part --engine base --part $part >> runs/e0_m0_driver.log 2>&1
  echo "$(date -u +%FT%TZ) finished m0_$part exit=$?" >> runs/e0_m0_driver.log
done
echo "$(date -u +%FT%TZ) ALL_DONE" >> runs/e0_m0_driver.log
