#!/bin/bash
# P8' Step 3 (D56/D58, REPORT §19): DEV-VAL once — A0+B* and E*+B*, B* = the budget with the largest DEV-EDIT pass margin among those
# satisfying D52 (a) (D58). P69: the first launch passed '--part dev_val' wrongly and ran a DEV-EDIT job; always smoke the path first.
#   bash runs/p8/step3_devval.sh        (runs/p8/frontier_dev_edit.json must exist)
cd "$(dirname "$0")/../.."
O=runs/p8/step3_all.out
# D58: B* = the budget with the largest DEV-EDIT pass margin E*+B - A0+B among the budgets that satisfy D52 (a); ties -> the smaller
B=$(.venv/bin/python -c "import json;d=json.load(open('runs/p8/frontier_dev_edit.json'))['d52']['a'];o=[x for x in d if x['ok']];print(min(o, key=lambda x:(-(x['pass_E']-x['pass_A0']), x['B']))['B'] if o else '')")
E=$(.venv/bin/python -c "import json;print(json.load(open('runs/p8/step1_select.json'))['E_star'].replace('p7_screen_','').replace('p8_screen_','').replace('_greedy',''))")
[ -n "$B" ] || { echo "[$(date -u +%FT%TZ)] no B*: D52 (a) holds for no budget; Step 3 not run" >> $O; exit 1; }
echo "[$(date -u +%FT%TZ)] === STEP3 start; B*=$B E*=$E" >> $O
for X in "A0 $B" "$E $B"; do
  set -- $X
  echo "[$(date -u +%FT%TZ)] === dev_val $1 + $2" >> $O
  bash runs/p8/step2_front.sh $1 $2 --part dev_val >> $O 2>&1
  echo "[$(date -u +%FT%TZ)] === dev_val $1 + $2 exit=$?" >> $O
done
.venv/bin/python src/eval/confirm_score.py --b-star $B >> $O 2>&1
echo "[$(date -u +%FT%TZ)] STEP3 DONE" >> $O
