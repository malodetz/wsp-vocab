#!/bin/bash
# serial GPU driver v2: step 0a round trip (retry), then step 1 greedy SELECT (rerun after P45)
cd "$(dirname "$0")/../.."
echo "[$(date -u +%FT%TZ)] driver v2 start" >> runs/p5/driver.out
bash runs/p5/step0a_roundtrip.sh
bash runs/p5/step1_select_greedy.sh
echo "[$(date -u +%FT%TZ)] driver v2 done" >> runs/p5/driver.out
