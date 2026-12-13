#!/bin/bash
# P8': after Step 2 — Step 3 (only if D52 succeeds), then the Step 4 GPU tests: the model-free end-to-end smoke of the loop
# harness with one real screen check, the brief (needs B*), and a cheap shakedown editor session (cap 1 USD, 1 check, 45 min).
cd "$(dirname "$0")/../.."
O=runs/p8/step34_chain.out
echo "[$(date -u +%FT%TZ)] === waiting for STEP2 DONE" >> $O
while ! grep -q "STEP2 DONE" runs/p8/step2_all.out; do sleep 30; done
if .venv/bin/python -c "import json,sys; sys.exit(0 if json.load(open('runs/p8/frontier_dev_edit.json'))['d52']['success'] else 1)"; then
  echo "[$(date -u +%FT%TZ)] === D52 success -> Step 3 (DEV-VAL)" >> $O
  bash runs/p8/step3_devval.sh >> $O 2>&1
else
  echo "[$(date -u +%FT%TZ)] === D52 not met -> no Step 3" >> $O
fi
mkdir -p runs/p8/editor
.venv/bin/python src/model/loop_brief.py >> $O 2>&1
echo "[$(date -u +%FT%TZ)] === e2e screen smoke (GPU)" >> $O
WSP_SGLANG_START_TIMEOUT=1500 .venv/bin/python tools/loop_e2e.py --session e2e_loop_screen --screen > runs/p8/editor/e2e_screen.out 2>&1
echo "[$(date -u +%FT%TZ)] e2e exit=$?" >> $O
echo "[$(date -u +%FT%TZ)] === shakedown session (z-ai/glm-5.4, cap 1 USD)" >> $O
bash runs/p8/step4_session.sh ed-loop-shakedown z-ai/glm-5.4 1.0 1 45 >> $O 2>&1
echo "[$(date -u +%FT%TZ)] shakedown exit=$?" >> $O
bash ext/wsp-editor/preflight_loop.sh --session ed-loop-shakedown --e2e e2e_loop_screen --cap 6.5 >> $O 2>&1
echo "[$(date -u +%FT%TZ)] CHAIN DONE" >> $O
