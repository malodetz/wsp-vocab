#!/bin/bash
# P8' Step 1 (D53/D54, REPORT §19): HOLD channel statistics -> E1-tau selection -> tap probes (unedited pairing check, the P7'
# top-64 set, the E1-tau set) -> the three screening runs in the pre-registered order (beta 0.5, E1-tau, beta 0.75).
# GPU jobs one at a time: the offline passes through runs/jobwrap.sh; each screening server is its own jobwrap job (P63).
# The new script is smoked on 2 HOLD documents (one looper + one clean) first.
cd "$(dirname "$0")/../.."
O=runs/p8/step1_all.out; PY=.venv/bin/python; T=runs/p8/tau
echo "[$(date -u +%FT%TZ)] === STEP1 start" >> $O
bash runs/jobwrap.sh $PY src/gates/loop_tau.py collect --limit 2 >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] SMOKE COLLECT FAILED" >> $O; exit 1; }
$PY src/gates/loop_tau.py select --sums $T/smoke_sums.npz --out-dir $T/smoke_arms --res-file $T/smoke_select.json >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] SMOKE SELECT FAILED" >> $O; exit 1; }
bash runs/jobwrap.sh $PY src/gates/loop_tau.py probe --limit 2 >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] SMOKE PROBE FAILED" >> $O; exit 1; }
MX=$($PY -c "import json;print(json.load(open('$T/probe_unedited_smoke.json'))['table'][0]['max_abs'])")
echo "[$(date -u +%FT%TZ)] smoke done; unedited pairing max_abs=$MX" >> $O
if $PY -c "import sys; sys.exit(0 if float('$MX') < 1e-2 else 1)"; then :; else echo "[$(date -u +%FT%TZ)] PAIRING CHECK FAILED (unedited forward != stored dump)" >> $O; exit 1; fi
echo "[$(date -u +%FT%TZ)] === collect HOLD" >> $O
bash runs/jobwrap.sh $PY src/gates/loop_tau.py collect >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] COLLECT FAILED" >> $O; exit 1; }
$PY src/gates/loop_tau.py select >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] SELECT FAILED" >> $O; exit 1; }
$PY src/gates/loop_tau.py arms >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] ARMS FAILED" >> $O; exit 1; }
echo "[$(date -u +%FT%TZ)] === probe top64 beta1" >> $O
bash runs/jobwrap.sh $PY src/gates/loop_tau.py probe --arm runs/p7/arms/E1_b1_top64.json --name top64_b1 >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] PROBE top64 FAILED" >> $O; exit 1; }
echo "[$(date -u +%FT%TZ)] === probe tau64 beta1" >> $O
bash runs/jobwrap.sh $PY src/gates/loop_tau.py probe --arm runs/p8/arms/E1_b1_tau64.json --name tau64_b1 >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] PROBE tau FAILED" >> $O; exit 1; }
bash runs/p8/step1_arm.sh E1_b0p5_top64 --smoke >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] SMOKE ARM FAILED" >> $O; exit 1; }
echo "[$(date -u +%FT%TZ)] === smoke screen ok; checking" >> $O
$PY -c "import json;m=json.load(open('runs/p8_screen_E1_b0p5_top64_greedy_smoke/metrics.json'));print('smoke cross_check_ok', m['nfe']['cross_check_ok'], 'n', m['n'], 'tok/s', m['nfe']['decode_tokens_per_s'])" >> $O 2>&1
for A in E1_b0p5_top64 E1_b1_tau64 E1_b0p75_top64; do
  echo "[$(date -u +%FT%TZ)] === screen $A" >> $O
  bash runs/p8/step1_arm.sh $A >> $O 2>&1
  echo "[$(date -u +%FT%TZ)] === screen $A exit=$?" >> $O
  $PY src/eval/step1_select.py >> $O 2>&1 || true
done
echo "[$(date -u +%FT%TZ)] STEP1 DONE" >> $O
