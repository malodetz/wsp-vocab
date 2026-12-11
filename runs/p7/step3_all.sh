#!/bin/bash
# P7' Step 3: the screening runs in order (one GPU job at a time); A0 first. T=0.2 seed for A0 and (later) the promoted arms.
cd "$(dirname "$0")/../.."
O=runs/p7/step3_all.out
for A in A0 E1_b3_top64 E1_b1_top64 E1_b6_top64 E1_b3_all E1_b1_all E1_b6_all E2_band_b3_all E3_bias E4_control_b3_top64; do
  echo "[$(date -u +%FT%TZ)] === $A" >> $O
  bash runs/p7/step3_arm.sh $A greedy >> $O 2>&1
done
echo "[$(date -u +%FT%TZ)] ALL DONE" >> $O
