#!/bin/bash
# A5 (amendment v1.2): TS-gain-32 patches (mean, exp, last-first, stat-v2), DEV-VAL probes only (no generation),
# then choose the editor start state = the arm with the lowest first-position KL_in among mean, exp, last-first.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"; . .venv/bin/activate
TG=runs/e1_select/TS-gain-32/tokens.json
python src/model/build_patch.py --tokens $TG --init mean --scope S0 --out patches/mean_gain32 | tail -1
python src/model/build_patch.py --tokens $TG --init mean --scope S1 --out patches/mean_gain32_s1 | tail -1
python src/model/build_patch.py --tokens $TG --init exp --scope S1 --out patches/exp_gain32 | tail -1
python src/model/build_patch.py --tokens $TG --init last-first --scope S1 --out patches/lastfirst_gain32 | tail -1
for a in mean:mean_gain32 exp:exp_gain32 lastfirst:lastfirst_gain32 statv2:statv2_gain32; do A=${a%%:*}; D=${a##*:}
  python src/probes/probes.py --engine patch:patches/$D --part dev_val --out runs/${A}_gain32_probes > runs/${A}_gain32_probes.log 2>&1 || echo "probes $A failed"
done
python - <<'PY'
import json, shutil, pathlib
res={}
for a in ("mean","exp","lastfirst"):
    p=pathlib.Path(f"runs/{a}_gain32_probes/probes.json")
    if p.exists(): res[a]=json.load(open(p)).get("KL_in_first_mean")
best=min((k for k in res if res[k] is not None), key=lambda k: res[k])
src={"mean":"patches/mean_gain32_s1","exp":"patches/exp_gain32","lastfirst":"patches/lastfirst_gain32"}[best]
if pathlib.Path("patches/start_gain32").exists(): shutil.rmtree("patches/start_gain32")
shutil.copytree(src, "patches/start_gain32")
json.dump({"arm":best,"KL_in_first":res,"start_patch":"patches/start_gain32","note":"A5: lowest first-position KL_in among mean/exp/last-first on TS-gain-32 (DEV-VAL probes)"}, open("runs/a5_start_state.json","w"), indent=1)
print(json.dumps({"chosen":best,"KL_in_first":res}))
PY
