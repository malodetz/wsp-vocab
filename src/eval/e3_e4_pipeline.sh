#!/bin/bash
# E3 + E4 on TS-std-8 (SPEC §10): static arms, probes + DEV-VAL generation each; then collect_select -> stat (+controls) -> ridge;
# probes for stat/ridge on SELECT (where fitted) and DEV-VAL (overfitting control); DEV-VAL generation for stat/stat-rand/ridge.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"; . .venv/bin/activate
LOG=runs/e3_e4_pipeline.log; echo "[$(date -u +%FT%TZ)] E3/E4 pipeline start" | tee -a $LOG
TS=runs/e1_select/TS-std-8/tokens.json
test -f $TS || { echo "TS-std-8 missing (run e1_pipeline.sh)"; exit 1; }
python src/model/build_patch.py --tokens $TS --init mean --scope S0 --out patches/mean_std8 2>&1 | tail -1 | tee -a $LOG
python src/model/build_patch.py --tokens $TS --init exp --scope S1 --out patches/exp_std8 2>&1 | tail -1 | tee -a $LOG
python src/model/build_patch.py --tokens $TS --init last-first --scope S1 --out patches/lastfirst_std8 2>&1 | tail -1 | tee -a $LOG
python src/model/build_patch.py --tokens $TS --init mean --scope S0 --out patches/inputonly_std8 --mask-output 2>&1 | tail -1 | tee -a $LOG
for arm in mean:mean_std8 exp:exp_std8 lastfirst:lastfirst_std8 inputonly:inputonly_std8; do
  A=${arm%%:*}; D=${arm##*:}
  bash src/eval/run_arm.sh $A patches/$D $TS dev_val >> $LOG 2>&1 || echo "run_arm $A failed" | tee -a $LOG
done
echo "[$(date -u +%FT%TZ)] E3 arms done" | tee -a $LOG
python -u src/baselines/collect_select.py --tokens $TS --out runs/e4_collect 2>&1 | tail -3 | tee -a $LOG
python src/baselines/stat.py --collect runs/e4_collect --tokens $TS --out patches/stat_std8 2>&1 | tail -12 | tee -a $LOG
python src/baselines/stat.py --collect runs/e4_collect --tokens $TS --control rand --out patches/statrand_std8 2>&1 | tail -3 | tee -a $LOG
python src/baselines/stat.py --collect runs/e4_collect --tokens $TS --control perm --out patches/statperm_std8 2>&1 | tail -3 | tee -a $LOG
python src/baselines/ridge.py --collect runs/e4_collect --tokens $TS --input-from patches/stat_std8 --out patches/ridge_std8 2>&1 | tail -12 | tee -a $LOG
# overfitting control: probes on SELECT (fit data) and DEV-VAL for stat and ridge
for arm in stat:stat_std8 ridge:ridge_std8; do A=${arm%%:*}; D=${arm##*:}
  python src/probes/probes.py --engine patch:patches/$D --part select --out runs/${A}_select_probes >> $LOG 2>&1 || true
done
for arm in stat:stat_std8 statrand:statrand_std8 ridge:ridge_std8; do
  A=${arm%%:*}; D=${arm##*:}
  bash src/eval/run_arm.sh $A patches/$D $TS dev_val >> $LOG 2>&1 || echo "run_arm $A failed" | tee -a $LOG
done
echo "[$(date -u +%FT%TZ)] E4 arms done" | tee -a $LOG
