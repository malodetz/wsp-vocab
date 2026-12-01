#!/bin/bash
# waits for the step-1 SELECT run (driver v2 #1) to finish, then runs the step 0a round trip with the fixed runner (P45) and server script (P47)
cd "$(dirname "$0")/../.."
while ! grep -q "driver v2 done" runs/p5/driver.out 2>/dev/null; do sleep 30; done
echo "[$(date -u +%FT%TZ)] driver 0a-retry2 start" >> runs/p5/driver.out
bash runs/p5/step0a_roundtrip.sh
echo "[$(date -u +%FT%TZ)] driver 0a-retry2 done" >> runs/p5/driver.out
