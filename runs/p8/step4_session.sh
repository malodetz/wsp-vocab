#!/bin/bash
# P8' Step 4 (D57, REPORT §19): one paid S2 loop-edit editor session (OpenRouter model, CPU-only loop kernel, screen checks on the GPU).
#   bash runs/p8/step4_session.sh <session id> <openrouter model id> <usd cap> [check budget = 3] [time limit min = 120]
# The brief is runs/p8/editor/brief.md (src/model/loop_brief.py). Final status JSON -> runs/p8/editor/<session>.out; the session
# directory sessions/<id>/ holds brief, transcript, kernel log, checks and the submitted patch.
cd "$(dirname "$0")/../.."
SES=$1; MODEL=$2; CAP=$3; CB=${4:-3}; TL=${5:-120}; THINK=${6:-high}
[[ "$MODEL" == */*/* ]] || MODEL="openrouter/$MODEL"   # pi resolves '<provider>/<vendor>/<model>'; OpenRouter ids are vendor/model
export PATH="$HOME/.local/bin:$PATH"; mkdir -p runs/p8/editor
O=runs/p8/editor/$SES.out
echo "[$(date -u +%FT%TZ)] session $SES model=$MODEL cap=$CAP checks=$CB limit=$TL min" > $O
node ext/wsp-editor/cli.mjs --task loop --scope S2 --editor-model "$MODEL" --brief-file runs/p8/editor/brief.md --check-budget $CB --time-limit-min $TL --usd-cap $CAP --session $SES --thinking $THINK >> $O 2>&1
RC=$?
echo "[$(date -u +%FT%TZ)] exit $RC" >> $O
exit $RC
