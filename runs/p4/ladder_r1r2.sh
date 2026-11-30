#!/bin/bash
cd "$(dirname "$0")/../.."
bash runs/p4/rung.sh R1_E0 runs/p3/TS3-64/tokens.json runs/p4/rows_TS3-64/rows_E0.npz
bash runs/p4/rung.sh R2_L1 runs/p3/TS3-64/tokens.json runs/p4/rows_TS3-64/rows_L1.npz
echo "[$(date -u +%FT%TZ)] ladder r1r2 done" >> runs/p4/ladder.out
