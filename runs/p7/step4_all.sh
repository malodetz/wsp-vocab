#!/bin/bash
# P7' Step 4 (D41): top arm on DEV-EDIT (150), plain (32k) and with A1b-8192; then the second arm plain.
cd "$(dirname "$0")/../.."
O=runs/p7/step4_all.out
for X in "E1_b1_top64 plain" "E1_b1_top64 a1b" "E1_b1_all plain"; do
  set -- $X
  echo "[$(date -u +%FT%TZ)] === $1 $2" >> $O
  bash runs/p7/step4_arm.sh $1 $2 >> $O 2>&1
done
echo "[$(date -u +%FT%TZ)] STEP4 DONE" >> $O
