#!/bin/bash
# P5b' D39 — one GPU rung R1'' on DEV-EDIT with the final set (D38 kept ∩ input gate): greedy, 32k, A0 prompt, D20 encoding, untied export.
#   bash runs/p5b/rung_R1pp.sh <name> <tokens.json> <E_in-variant> <dspark|nodraft>
# dspark: A0 configuration (DSpark on) — D39(b) metrics (src/eval/rung_d39.py --dspark); nodraft: target-only, pass@1 + tokens/solve (D39 a).
# The first emission plausibility (DSpark variant) is a GPU job and runs through jobwrap after the server is stopped.
cd "$(dirname "$0")/../.."
NAME=$1; TOKENS=$2; V=$3; MODE=${4:-dspark}
E=models_v2/t3_export/$NAME; L=runs/p0_t3/sglang_p5b_$NAME.log; O=runs/p5b/rung_$NAME.out
mkdir -p runs/p5b
echo "[$(date -u +%FT%TZ)] rung $NAME ($MODE) start" >> $O
.venv/bin/python tools/rows_t3.py --ids $TOKENS --E_in runs/p5b/input_gate_final/rows_E_in_$V.npz --U_out runs/p5b/plaus/gate/rows_U_kept.npz --out runs/p5b/rows_$NAME.npz >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] ROWS FAILED" >> $O; exit 1; }
.venv/bin/python tools/export_t3.py --out $E --untie --rows runs/p5b/rows_$NAME.npz >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] EXPORT FAILED" >> $O; exit 1; }
if [ "$MODE" = dspark ]; then SPEC="--dspark"; else SPEC=""; fi
DRAFT=""; [ "$MODE" = dspark ] && DRAFT="--speculative-draft-model-path $PWD/$E/drafter"
WSP_SGLANG_START_TIMEOUT=900 bash src/eval/sglang_server.sh start p5b_$NAME $SPEC --skip-tokenizer-init --context-length 32768 --mem-fraction-static 0.85 --model-path $PWD/$E/target $DRAFT >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] SERVER FAILED" >> $O; exit 1; }
.venv/bin/python src/eval/sglang_run.py --run-id p5b_sanity20_$NAME --sanity-20 --batch-1 --max-new-tokens 2048 --patch $TOKENS > runs/p5b/sanity_$NAME.out 2>&1
.venv/bin/python src/eval/sglang_run.py --run-id p5b_${NAME}_dev_edit --part dev_edit --arm $NAME --max-new-tokens 0 --context 32768 --chunk 32 --server-log $L --patch $TOKENS > runs/p5b/rung_${NAME}_run.out 2>&1
echo "[$(date -u +%FT%TZ)] generation done; stopping server" >> $O
bash src/eval/sglang_server.sh stop p5b_$NAME >> $O 2>&1
sync
if [ "$MODE" = dspark ]; then bash runs/jobwrap.sh .venv/bin/python src/eval/first_emission_plausibility.py --run-id p5b_${NAME}_dev_edit --patch $TOKENS >> $O 2>&1; fi
bash src/eval/evaluate.sh p5b_${NAME}_dev_edit 8 6 > /dev/null 2>&1
.venv/bin/python src/eval/metrics.py p5b_${NAME}_dev_edit lfm2_a0_dev_edit_ctx32k > runs/p5b/eval_$NAME.out 2>&1
if [ "$MODE" = dspark ]; then D="--dspark"; else D="--no-drafter"; fi
.venv/bin/python src/eval/rung_d39.py --run-id p5b_${NAME}_dev_edit --baseline lfm2_a0_dev_edit_ctx32k --gate runs/p5b/plaus/gate/plausibility_gate.json $D >> $O 2>&1
echo "[$(date -u +%FT%TZ)] rung $NAME done" >> $O
