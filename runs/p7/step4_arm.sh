#!/bin/bash
# P7' Step 4: a promoted arm on DEV-EDIT (150), greedy, A0 config (32k), alone and combined with A1b-8192 (D15 budget forcing).
#   bash runs/p7/step4_arm.sh <arm> [plain|a1b]
cd "$(dirname "$0")/../.."
NAME=$1; MODE=${2:-plain}
E=models_v2/t3_export/p7_$NAME
if [ "$MODE" = a1b ]; then RID="p7_dev_edit_${NAME}_a1b8192"; B="--budget 8192 --max-new-tokens 0"; else RID="p7_dev_edit_${NAME}"; B="--max-new-tokens 0"; fi
L=runs/p0_t3/sglang_$RID.log; O=runs/p7/step4_$RID.out
echo "[$(date -u +%FT%TZ)] $RID start" >> $O
[ -f $E/export_manifest.json ] || .venv/bin/python tools/edit_export_t3.py --out $E --edit runs/p7/arms/$NAME.json >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] EXPORT FAILED" >> $O; exit 1; }
WSP_SGLANG_START_TIMEOUT=900 bash src/eval/sglang_server.sh start $RID --dspark --context-length 32768 --mem-fraction-static 0.85 --model-path $PWD/$E/target >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] SERVER FAILED" >> $O; exit 1; }
.venv/bin/python src/eval/sglang_run.py --run-id $RID --part dev_edit --arm $NAME-$MODE $B --context 32768 --chunk 32 --server-log $L > runs/p7/step4_${RID}_run.out 2>&1
echo "[$(date -u +%FT%TZ)] generation done; stopping server" >> $O
bash src/eval/sglang_server.sh stop $RID >> $O 2>&1
sync -f "$PWD" 2>&1 || true   # P65: never a global sync on WSL2 (a stuck 9p flush blocks it for good)
bash src/eval/evaluate.sh $RID 8 6 > /dev/null 2>&1
.venv/bin/python src/eval/metrics.py $RID lfm2_a0_dev_edit_ctx32k > runs/p7/eval_$RID.out 2>&1
.venv/bin/python src/eval/accept_score.py --run-id $RID >> $O 2>&1
echo "[$(date -u +%FT%TZ)] $RID done" >> $O
