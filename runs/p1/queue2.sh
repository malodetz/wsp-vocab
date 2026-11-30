#!/bin/bash
# P1' GPU queue (sequential; servers under jobwrap): drafter-OFF subset -> A3a NGRAM -> P2-lite corpus (seeded) -> A3b NGRAM+corpus
cd "$(dirname "$0")/../.."
S="bash src/eval/sglang_server.sh"
L=runs/p0_t3
echo "[$(date -u +%FT%TZ)] q2 start" >> runs/p1/queue2.out
# 1) drafter OFF, same 32 problems / same batch as A0's first chunk (wall-clock only)
$S stop q2_pre >/dev/null 2>&1; sync
$S start q2_off_a1 --context-length 32768 --mem-fraction-static 0.85 >> runs/p1/queue2.out 2>&1
.venv/bin/python src/eval/sglang_run.py --run-id lfm2_a0_dev_val_ctx32k_off32 --part dev_val --limit 32 --arm A0-off --max-new-tokens 0 --context 32768 --chunk 32 --server-log $L/sglang_q2_off_a1.log > runs/p1/off32.out 2>&1
$S stop q2_off_a1 >> runs/p1/queue2.out 2>&1
# 2) A3a: NGRAM alone
$S start q2_ngram_a1 --speculative-algorithm NGRAM --speculative-num-steps 3 --speculative-num-draft-tokens 4 --context-length 32768 --mem-fraction-static 0.85 --disable-radix-cache >> runs/p1/queue2.out 2>&1
if grep -q "READY" <(tail -3 $L/sglang_q2_ngram_a1.log); then
  .venv/bin/python src/eval/sglang_run.py --run-id lfm2_a3a_ngram_dev_val_ctx32k --part dev_val --arm A3a-NGRAM --max-new-tokens 0 --context 32768 --chunk 32 --server-log $L/sglang_q2_ngram_a1.log > runs/p1/a3a.out 2>&1
else echo "[$(date -u +%FT%TZ)] A3a server FAILED" >> runs/p1/queue2.out; fi
$S stop q2_ngram_a1 >> runs/p1/queue2.out 2>&1
# 3) P2-lite corpus: SELECT, T=0.2, n=2, DSpark on, server seed recorded
$S start q2_corpus_a1 --dspark --context-length 32768 --mem-fraction-static 0.85 --random-seed 20261130 >> runs/p1/queue2.out 2>&1
.venv/bin/python src/eval/sglang_run.py --run-id p2lite_select_t02_n2 --part select --arm P2-lite --temperature 0.2 --n 2 --max-new-tokens 0 --context 32768 --chunk 32 --server-log $L/sglang_q2_corpus_a1.log --corpus p2lite_select_t02_n2 > runs/p1/p2lite.out 2>&1
$S stop q2_corpus_a1 >> runs/p1/queue2.out 2>&1
# 4) A3b: NGRAM + the P2-lite corpus as external draft dictionary
if [ -f data/corpus_v2/p2lite_select_t02_n2.jsonl ]; then
  .venv/bin/python - <<'PY'
import json
rows=[json.loads(l) for l in open("data/corpus_v2/p2lite_select_t02_n2.jsonl")]
with open("data/corpus_v2/p2lite_external_corpus.jsonl","w") as f:
    for r in rows: f.write(json.dumps({"text": r["text"]})+"\n")
PY
  $S start q2_ngram_ext_a1 --speculative-algorithm NGRAM --speculative-num-steps 3 --speculative-num-draft-tokens 4 --speculative-ngram-external-corpus-path data/corpus_v2/p2lite_external_corpus.jsonl --context-length 32768 --mem-fraction-static 0.85 --disable-radix-cache >> runs/p1/queue2.out 2>&1
  if grep -q "READY" <(tail -3 $L/sglang_q2_ngram_ext_a1.log); then
    .venv/bin/python src/eval/sglang_run.py --run-id lfm2_a3b_ngramext_dev_val_ctx32k --part dev_val --arm A3b-NGRAM+corpus --max-new-tokens 0 --context 32768 --chunk 32 --server-log $L/sglang_q2_ngram_ext_a1.log > runs/p1/a3b.out 2>&1
  else echo "[$(date -u +%FT%TZ)] A3b server FAILED" >> runs/p1/queue2.out; fi
  $S stop q2_ngram_ext_a1 >> runs/p1/queue2.out 2>&1
fi
echo "[$(date -u +%FT%TZ)] q2 done" >> runs/p1/queue2.out
