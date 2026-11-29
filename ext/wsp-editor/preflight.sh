#!/usr/bin/env bash
# Paid-session pre-flight (SPEC §13 loop rules; amendment v1.4 A25). Every item is read from artefacts on disk.
#   bash ext/wsp-editor/preflight.sh [--session ed-glm-2] [--cap 10]
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
SES="ed-glm-2"; CAP=10
while [[ $# -gt 0 ]]; do case "$1" in --session) SES="$2"; shift 2;; --cap) CAP="$2"; shift 2;; *) shift;; esac; done
ok=0; bad=0
chk() { if [ "$1" = "0" ]; then echo "ok   $2"; ok=$((ok+1)); else echo "FAIL $2"; bad=$((bad+1)); fi; }
. .venv/bin/activate
[ -n "${OPENROUTER_API_KEY:-}" ]; chk $? "OPENROUTER_API_KEY set (non-empty)"
python -c "import json,sys; d=json.load(open('runs/e2_tok_tests/metrics.json')); sys.exit(0 if all(v['passed'] for v in d.values()) and len(d)>=4 else 1)"; chk $? "tokenizer tests (5.4) passed on >=4 real sets"
python -c "import json,sys; d=json.load(open('runs/e2_identity/metrics.json')); sys.exit(0 if d['passed'] else 1)"; chk $? "wrapper identity test (exact, 128-token prefixes, 50 SELECT problems)"
python -c "import json,sys; d=json.load(open('runs/e5_selftest/report.json')); sys.exit(0 if d['passed'] else 1)"; chk $? "extension self-test passed"
python -m pytest -q tests/ >/dev/null 2>&1; chk $? "default test suite (guard: solvers still blocked; kernel rules: forward budget, per-call timeout, auto-submit; accounting proxies)"
if [ "$(uname)" = "Darwin" ]; then SBOK="[ -f sessions/sb-fork-test/kernel.sb ]"; else SBOK="bash tests/test_sandbox.sh >/dev/null 2>&1"; fi
[ -f sessions/mini-e2e/checks/mini_01/run/custom_outputs_codegeneration_output_eval_all.json ] && eval "$SBOK"; chk $? "P19 evidence: real-kernel 2-problem mini check end to end under the sandbox + sandbox test passes on this OS"
python -c "import json,sys; d=json.load(open('runs/statv2safe_freeze.json')); sys.exit(0 if d else 1)"; chk $? "stat-v2-safe list frozen (A17)"
[ -f runs/statv2safe_dev_val/metrics_eval.json ] && [ -f runs/statv2safe_dev_val/probes/probes.json ]; chk $? "stat-v2-safe measured: DEV-VAL probes + DEV-VAL-fast (A17)"
for f in runs/mini_list.json runs/mini_ref_m0/metrics.json runs/check_durations.json runs/baseline_probe_statv2_std8.json runs/control_nll_base.json; do [ -f "$f" ]; chk $? "prep file $f"; done
# A25 gate on the GLM session: >= 2 successful probe checks AND an explicit submit (auto-submit does not count)
python3 - "$SES" <<'PY'
import json, sys, pathlib
s = pathlib.Path("sessions")/sys.argv[1]
st = json.load(open(s/"status.json"))
n_probe = 0
for l in open(s/"kernel_log.jsonl"):
    r = json.loads(l)
    if r.get("event") == "check" and r.get("kind") == "probe" and r.get("ok") is True: n_probe += 1
explicit = bool(st.get("explicit_submit")) and (s/"patch"/"manifest.json").exists()
sys.exit(0 if (st["state"] == "completed" and explicit and n_probe >= 2) else 1)
PY
chk $? "GLM session $SES: completed, >= 2 successful probe checks, explicit submit (A25 gate)"
CUM=$(python -c "
import csv; r=list(csv.DictReader(open('LEDGER.csv'))); print(round(sum(float(x['usd']) for x in r),4))")
python -c "import sys; c=float('$CUM')+2*float('$CAP'); sys.exit(0 if c<=90 else 1)"; chk $? "budget: cumulative $CUM USD + 2 sessions x $CAP <= 90"
for m in openai/gpt-6-astra anthropic/claude-fable-5.2; do (cd /tmp && pi --list-models "$m" 2>/dev/null | grep -E "^openrouter\s+$m\s" >/dev/null); chk $? "pi catalogue lists openrouter/$m for this key"; done
echo "---- $ok ok, $bad failed"; exit $([ $bad -eq 0 ] && echo 0 || echo 1)
