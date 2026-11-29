#!/bin/bash
# A12 gate check for one GLM session: completed + submitted a valid patch + >= 1 successful probe check.
# usage: bash runs/pilot_gate.sh ed-glm-2   -> prints OK or FAIL with reasons
cd "$(dirname "$0")/.."
S=sessions/$1
ok=1; reasons=""
python3 - "$S" <<'PY' || ok=0
import json, sys, pathlib
s=pathlib.Path(sys.argv[1]); st=json.load(open(s/"status.json"))
assert st["state"]=="completed", f"state={st['state']}"
assert st["submitted"], "not submitted"
assert (s/"patch"/"manifest.json").exists() and (s/"patch"/"delta.safetensors").exists(), "no valid patch files"
ok_probe=0
for l in open(s/"kernel_log.jsonl"):
    r=json.loads(l)
    if r.get("event")=="check" and r.get("kind")=="probe" and r.get("ok") is True: ok_probe+=1
assert ok_probe>=1, f"successful probe checks={ok_probe}"
print(f"ok: completed, submitted, successful probe checks={ok_probe}, checks={st['checks']}")
PY
[ $ok -eq 0 ] && reasons="gate NOT met"
echo "PILOT_GATE $1: $([ $ok -eq 1 ] && echo OK || echo FAIL) $reasons"
exit $([ $ok -eq 1 ] && echo 0 || echo 1)
