#!/bin/bash
# P7' Step 3 remainder after D49: E3, then the E4 control (E2 aborted); T=0.2 seed for A0 afterwards if time permits.
cd "$(dirname "$0")/../.."
O=runs/p7/step3_rest.out
for A in E3_bias E4_control_b3_top64; do
  echo "[$(date -u +%FT%TZ)] === $A" >> $O
  bash runs/p7/step3_arm.sh $A greedy >> $O 2>&1
done
echo "[$(date -u +%FT%TZ)] REST DONE" >> $O
