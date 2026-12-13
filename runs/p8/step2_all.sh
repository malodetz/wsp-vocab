#!/bin/bash
# P8' Step 2 (D55, REPORT §19): the frontier points in the pre-registered order A0+12288, E*+12288, A0+16384, E*+16384
# (+ E*+8192 when E* is a P8' arm, so that the paired 8k point exists). E* = runs/p8/step1_select.json (default: E1_b1_top64).
cd "$(dirname "$0")/../.."
O=runs/p8/step2_all.out
E=$(.venv/bin/python -c "import json;d=json.load(open('runs/p8/step1_select.json'));print(d['E_star'].replace('p7_screen_','').replace('p8_screen_','').replace('_greedy',''))")
ISNEW=$(.venv/bin/python -c "import json;print('no' if json.load(open('runs/p8/step1_select.json'))['E_star_is_default'] else 'yes')")
echo "[$(date -u +%FT%TZ)] === STEP2 start; E*=$E new=$ISNEW" >> $O
for X in "A0 12288" "$E 12288" "A0 16384" "$E 16384"; do
  set -- $X
  echo "[$(date -u +%FT%TZ)] === $1 + $2" >> $O
  bash runs/p8/step2_front.sh $1 $2 >> $O 2>&1
  echo "[$(date -u +%FT%TZ)] === $1 + $2 exit=$?" >> $O
done
if [ "$ISNEW" = yes ]; then
  echo "[$(date -u +%FT%TZ)] === $E + 8192 (new arm: paired 8k point)" >> $O
  bash runs/p8/step2_front.sh $E 8192 >> $O 2>&1
  echo "[$(date -u +%FT%TZ)] === $E + 8192 exit=$?" >> $O
fi
echo "[$(date -u +%FT%TZ)] STEP2 DONE" >> $O
