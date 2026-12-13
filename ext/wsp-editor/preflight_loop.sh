#!/usr/bin/env bash
# Paid-session pre-flight for S2 LOOP-edit sessions (P8' Step 4, D57 of REPORT §19). Every item is read from artefacts on disk.
#   bash ext/wsp-editor/preflight_loop.sh --session <shakedown id> --e2e <e2e session id> --cap <usd> --model <openrouter model id>
# Items: key, test suite (guard + loop kernel), extension self-test incl. the loop cycle, the model-free end-to-end smoke of the real
# loop kernel WITH a real screen check (tools/loop_e2e.py --screen), the artefacts the kernel and the brief are built from, the
# brief, a completed shakedown session (>= 1 scored screen check, explicit submit), the ledger cap, the model in the pi catalogue.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
SES=""; E2E=""; CAP=6.5; MODEL="openai/gpt-6.2-astra-pro"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --session|--e2e|--cap|--model) [[ $# -ge 2 && "$2" != --* ]] || { echo "Missing value for $1" >&2; exit 2; }; case "$1" in --session) SES="$2";; --e2e) E2E="$2";; --cap) CAP="$2";; --model) MODEL="$2";; esac; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
[[ "$SES" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ && "$E2E" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]] || { echo "Invalid session ID" >&2; exit 2; }
ok=0; bad=0
chk() { if [ "$1" = "0" ]; then echo "ok   $2"; ok=$((ok+1)); else echo "FAIL $2"; bad=$((bad+1)); fi; }
[[ -x .venv/bin/python ]] || { echo "Run project setup first" >&2; exit 1; }
. .venv/bin/activate
[ -n "${OPENROUTER_API_KEY:-}" ]; chk $? "OPENROUTER_API_KEY set (non-empty)"
python -m pytest -q tests/ >/dev/null 2>&1; chk $? "default test suite (guard + loop kernel + budget driver)"
node ext/wsp-editor/selftest.mjs > /tmp/p8_selftest.out 2>&1 && grep -q "SELFTEST PASSED" /tmp/p8_selftest.out; chk $? "extension self-test passed, incl. the loop cycle on the stub kernel"
compgen -G "sessions/$E2E/checks/screen_*/screen_score.json" >/dev/null && python - "$E2E" <<'PY'
import glob, json, sys
fs = glob.glob(f"sessions/{sys.argv[1]}/checks/screen_*/screen_score.json")
sys.exit(0 if fs and all(json.load(open(f)).get("ok") for f in fs) and json.load(open(f"sessions/{sys.argv[1]}/patch/manifest.json"))["n_changed"] > 0 else 1)
PY
chk $? "model-free end-to-end smoke $E2E: real loop kernel under bwrap, scored screen check(s), submitted patch"
for f in runs/p7/step1_loops.json runs/p7/dirs/directions.json runs/p7/dirs/collect.json runs/p8/editor_screen.json runs/p8/editor_screen_ref.json runs/p8/editor/brief.md runs/p8/frontier_dev_edit.json runs/p8/step1_select.json tools/loop_screen.sh tools/body_export_t3.py src/guard/loop_kernel.py; do [ -f "$f" ]; chk $? "artefact $f"; done
python3 - "$SES" <<'PY'
import json, sys, pathlib
s = pathlib.Path("sessions")/sys.argv[1]
st = json.load(open(s/"status.json"))
n = 0
for l in open(s/"kernel_log.jsonl"):
    r = json.loads(l)
    if r.get("event") == "check" and r.get("scored") and r.get("ok") is True: n += 1
explicit = bool(st.get("explicit_submit")) and (s/"patch"/"manifest.json").exists()
sys.exit(0 if (st["state"] == "completed" and explicit and n >= 1) else 1)
PY
chk $? "shakedown session $SES: completed, >= 1 scored screen check, explicit submit"
node --input-type=module - "$CAP" <<'JS'
import { ledgerCumulativeUsd, GLOBAL_HARD_STOP_USD as globalCap } from "./ext/wsp-editor/session.mjs";
const cap = Number(process.argv[2]);
const spent = ledgerCumulativeUsd();
console.log(`Ledger: spent ${spent}; proposed session cap ${cap}; global cap ${globalCap}; P8' editor budget 20 USD`);
process.exitCode = Number.isFinite(cap) && cap >= 0 && spent + cap <= globalCap && spent + cap <= 20 ? 0 : 1;
JS
chk $? "one proposed session fits the ledger cap and the 20 USD editor budget"
(cd /tmp && pi --list-models "$MODEL" 2>/dev/null | grep -E "^openrouter\s+$MODEL\s" >/dev/null); chk $? "pi catalogue lists openrouter/$MODEL for this key"
echo "---- $ok ok, $bad failed"; exit $([ $bad -eq 0 ] && echo 0 || echo 1)
