#!/bin/bash
# waits for the step-1 SELECT run (driver_0a_1) to finish, then re-runs the step 0a round trip (first attempt: export NameError, fixed)
cd "$(dirname "$0")/../.."
while ! grep -q "driver 0a+1 done" runs/p5/driver.out 2>/dev/null; do sleep 30; done
echo "[$(date -u +%FT%TZ)] driver 0a-retry start" >> runs/p5/driver.out
bash runs/p5/step0a_roundtrip.sh
echo "[$(date -u +%FT%TZ)] driver 0a-retry done" >> runs/p5/driver.out
