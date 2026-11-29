#!/bin/bash
# A18f/A18h/A24 prep on the GPU (run once per start patch / mini list):
#  1. baseline_probe_<start>.json = per-token DEV-EDIT probe metrics of the start patch (free of charge for the editor)
#  2. runs/control_nll_base.json (A21 reference)
#  3. runs/mini_ref_m0/ = M0 reference on the fixed 15-problem mini list (A24), timed -> check_durations.json
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"; . .venv/bin/activate
START="${1:-patches/statv2_std8}"; NAME="$(basename "$START")"; TS="$(python3 -c "import json;print(json.load(open('$START/manifest.json')).get('tokens_path',''))" 2>/dev/null || true)"
TS=runs/e1_select/TS-std-8/tokens.json
LOG=runs/a25_prep.log; echo "[$(date -u +%FT%TZ)] prep start $START" | tee -a $LOG
T0=$(date +%s)
python src/probes/probes.py --engine "patch:$START" --part dev_edit --out "runs/baseline_probe_dir_$NAME" >> $LOG 2>&1
T1=$(date +%s); PROBE_MIN=$(( (T1-T0)/60 ))
python - "$NAME" <<'PY' | tee -a $LOG
import json, sys
from pathlib import Path
name=sys.argv[1]
p=json.load(open(f"runs/baseline_probe_dir_{name}/probes.json"))
out={"part":"dev_edit","start_patch":name,"overall":{k:p.get(k) for k in ("n_probes","n_probes_greedy0","calib_out_mean","emit_recall","emit_fp","KL_in_first_mean","KL_in_next8_mean","top1_in_first","top1_in_next8","drift_old_KL_mean")},
     "tokens":{nid:{k:v.get(k) for k in ("text","n_probes","n_greedy0","calib_out_mean","emit_recall","KL_in_first_mean","KL_in_next8_mean","top1_in_first")} for nid,v in p["per_token"].items()}}
Path(f"runs/baseline_probe_{name}.json").write_text(json.dumps(out, indent=1)); print("baseline_probe written:", {k:(round(v,3) if isinstance(v,float) else v) for k,v in out["overall"].items()})
PY
python - <<'PY' | tee -a $LOG
import json, sys, numpy as np
sys.path.insert(0, ".")
from src.model.base import BaseEngine
from src.guard.kernel import Kernel
k = Kernel.__new__(Kernel); import mlx.core as mx
k.mx = mx; k.base = BaseEngine(); k.E = k.base.model.language_model.model.embed_tokens.weight
# reuse the kernel's NLL routine without starting a session
v = Kernel._control_nll(k, k.base)
json.dump({"control_nll_base": v}, open("runs/control_nll_base.json","w")); print("control_nll_base", round(v, 5))
PY
# M0 mini reference on the fixed 15 list (A24), timed
mkdir -p runs/mini_ref_m0
python - <<'PY' | tee -a $LOG
import json, time, sys, subprocess
sys.path.insert(0, ".")
from src.eval.prompts import lcb_messages, extract_code_openai_chat
from src.eval.runner import load_problems
from src.model.base import BaseEngine
import ast
ml=json.load(open("runs/mini_list.json")); qids=set(ml["question_ids"]); probs=[q for q in load_problems("dev_edit") if q["question_id"] in qids]
t0=time.time(); eng=BaseEngine(); recs=[]
for q in probs:
    g=eng.generate(eng.prompt_ids(lcb_messages(q)), 1024); code=extract_code_openai_chat(g["text"])
    try: ast.parse(code); syn=True
    except SyntaxError: syn=False
    recs.append({"question_id":q["question_id"],"out_tokens":g["steps"],"finish":g["finish"],"syntax_ok":syn,"text":g["text"],"code":code})
elapsed=time.time()-t0
run_dir="runs/mini_ref_m0/run"; import os; os.makedirs(run_dir, exist_ok=True)
all_ids=[q["question_id"] for q in load_problems("dev_edit")]
by={r["question_id"]:r for r in recs}
json.dump([{"question_id":q,"code_list":[by[q]["code"] if q in by else ""]} for q in all_ids], open(f"{run_dir}/custom_outputs.json","w"))
json.dump({"part":"dev_edit","engine":"base","max_old_tokens":1024,"note":"M0 mini reference on the fixed 15-problem list (A24)"}, open(f"{run_dir}/config.json","w"))
subprocess.run(["bash","src/eval/evaluate.sh",str(__import__("pathlib").Path(run_dir).resolve()),"12","6"], capture_output=True, text=True)
graded={x["question_id"]: bool(x["graded_list"][0]) for x in json.load(open(f"{run_dir}/custom_outputs_codegeneration_output_eval_all.json"))}
out={"n":len(recs),"pass@1":sum(graded.get(r["question_id"],False) for r in recs)/len(recs),"out_tokens_total":sum(r["out_tokens"] for r in recs),"max_old_tokens":1024,"generation_s":round(elapsed,1),"per_problem":[{k:v for k,v in r.items() if k not in ("text","code")} | {"pass":graded.get(r["question_id"],False)} for r in recs]}
json.dump(out, open("runs/mini_ref_m0/metrics.json","w")); print("mini_ref_m0:", {k:out[k] for k in ("n","pass@1","out_tokens_total","generation_s")})
MINI_MIN=round((elapsed+90)/60,1)
d=json.load(open("runs/check_durations.json")) if __import__("os").path.exists("runs/check_durations.json") else {}
d.update({"mini_min": MINI_MIN, "mini_note": f"15 problems x 1024 tokens, measured {round(elapsed)} s generation + ~90 s evaluation"})
json.dump(d, open("runs/check_durations.json","w")); print("check_durations:", d)
PY
python - "$PROBE_MIN" <<'PY' | tee -a $LOG
import json, sys, os
d=json.load(open("runs/check_durations.json")) if os.path.exists("runs/check_durations.json") else {}
d.update({"probe_min": int(sys.argv[1]), "probe_note": "measured: DEV-EDIT probes incl. drift + emit_fp (A18f)"})
json.dump(d, open("runs/check_durations.json","w")); print("check_durations:", d)
PY
echo "[$(date -u +%FT%TZ)] prep done" | tee -a $LOG
