#!/bin/bash
# E4 compute (no generation): collect SELECT activations -> stat (frozen formula) -> controls -> ridge (closed form).
cd $WSP_ROOT && . .venv/bin/activate
TS=runs/e1_select/TS-std-8/tokens.json
LOG=runs/e4_compute.log; echo "[$(date -u +%FT%TZ)] start" >> $LOG
python -u src/baselines/collect_select.py --tokens $TS --out runs/e4_collect >> $LOG 2>&1
python -u src/baselines/stat.py --collect runs/e4_collect --tokens $TS --out patches/stat_std8 >> $LOG 2>&1
python -u src/baselines/stat.py --collect runs/e4_collect --tokens $TS --control rand --out patches/statrand_std8 >> $LOG 2>&1
python -u src/baselines/stat.py --collect runs/e4_collect --tokens $TS --control perm --out patches/statperm_std8 >> $LOG 2>&1
python -u src/baselines/ridge.py --collect runs/e4_collect --tokens $TS --input-from patches/stat_std8 --out patches/ridge_std8 >> $LOG 2>&1
echo "[$(date -u +%FT%TZ)] done" >> $LOG
