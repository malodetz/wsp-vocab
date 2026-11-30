#!/bin/bash
# serial GPU driver: step 0a round trip, then step 1 greedy SELECT
cd "$(dirname "$0")/../.."
echo "[$(date -u +%FT%TZ)] driver 0a+1 start" >> runs/p5/driver.out
bash runs/p5/step0a_roundtrip.sh
bash runs/p5/step1_select_greedy.sh
echo "[$(date -u +%FT%TZ)] driver 0a+1 done" >> runs/p5/driver.out
