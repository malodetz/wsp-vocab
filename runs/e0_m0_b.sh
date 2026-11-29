#!/bin/bash
# E0.6 (continued): limit raised to 4096 old tokens (see REPORT P9). dev_val: redo truncated only; then dev_edit, select.
cd $WSP_ROOT && . .venv/bin/activate
python src/eval/runner.py --run-id m0_dev_val --engine base --part dev_val --max-old-tokens 4096 --redo-truncated >> runs/e0_m0_driver.log 2>&1
echo "$(date -u +%FT%TZ) finished m0_dev_val(4096) exit=$?" >> runs/e0_m0_driver.log
for part in dev_edit select; do
  python src/eval/runner.py --run-id m0_$part --engine base --part $part --max-old-tokens 4096 >> runs/e0_m0_driver.log 2>&1
  echo "$(date -u +%FT%TZ) finished m0_$part exit=$?" >> runs/e0_m0_driver.log
done
echo "$(date -u +%FT%TZ) ALL_DONE" >> runs/e0_m0_driver.log
