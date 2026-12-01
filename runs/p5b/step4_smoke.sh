#!/bin/bash
# P5b' step 4 smoke (process rule): the whole plausibility-gate chain end-to-end on 3 documents / 20 tokens.
cd "$(dirname "$0")/../.."
O=runs/p5b/step4_smoke.out; P=runs/p5b/plaus_smoke
echo "[$(date -u +%FT%TZ)] step4 smoke start" >> $O
bash runs/jobwrap.sh .venv/bin/python src/gates/plausibility_gate.py build --plaus $P --limit-docs 3 >> $O 2>&1 || { echo "BUILD FAILED" >> $O; exit 1; }
bash runs/jobwrap.sh .venv/bin/python src/gates/output_gate.py evaluate --constructions R1v1X,R1ldaX --limit 20 --save-w --results-dir $P/refit >> $O 2>&1 || { echo "REFIT FAILED" >> $O; exit 1; }
bash runs/jobwrap.sh .venv/bin/python src/gates/plausibility_gate.py gate --plaus $P --out $P/gate --limit 20 --allow-partial >> $O 2>&1 || { echo "GATE FAILED" >> $O; exit 1; }
echo "[$(date -u +%FT%TZ)] step4 smoke done" >> $O
