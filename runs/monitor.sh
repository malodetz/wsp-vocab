#!/usr/bin/env bash
# Read-only status line for a running editor session (never signals). usage: bash runs/monitor.sh ed-astra-2
cd "$(dirname "$0")/.."; S="$1"
python3 - "$S" <<'PY'
import json, os, sys, subprocess, time
S=sys.argv[1]; d=f"sessions/{S}"
st=json.load(open(f"{d}/status.json"))
# latest process-tree RSS from the sampler lines in runs/watchdog.log (fallback: ps sum over the job's pgid)
last=[l for l in open("runs/watchdog.log").read().splitlines() if "sample pgid=" in l]
tree=None
if last:
    import re; m=re.search(r"process_tree_rss=([0-9.]+)GB", last[-1]); fr=re.search(r"free=([0-9.]+)GB", last[-1]); tree=(float(m.group(1)) if m else None, float(fr.group(1)) if fr else None)
# latest kernel rss_gb from the tool results in the transcript (the field lives in results, not kernel_log events)
kern=None; n_warn=0
if os.path.exists(f"{d}/transcript.jsonl"):
    for l in open(f"{d}/transcript.jsonl"):
        try: r=json.loads(l)
        except Exception: continue
        if r.get("type")=="tool_execution_end" and r.get("toolName","").startswith("wsp_"):
            try:
                t=json.loads((r["result"].get("content") or [{}])[0].get("text","{}"))
                if isinstance(t,dict) and "rss_gb" in t: kern=t["rss_gb"]
                if isinstance(t,dict) and "memory_warning" in t: n_warn+=1
            except Exception: pass
ev=[json.loads(l) for l in open(f"{d}/kernel_log.jsonl")] if os.path.exists(f"{d}/kernel_log.jsonl") else []
ex=[r for r in ev if r.get("event")=="exec"]
checks=[(c.get("kind"), c.get("ok"), round((c.get("metrics") or {}).get("KL_in_first_mean") or 0,3), round((c.get("metrics") or {}).get("emit_recall") or 0,3)) for c in ev if c.get("event") in ("check","check_failed")]
print(f"{time.strftime('%H:%M')} {S} {st['state']} turns={st['turns']} usd={st['usd']:.2f} checks={st['checks']} submitted={st['submitted']} | tree_rss={tree[0] if tree else '?'}GB free={tree[1] if tree else '?'}GB kernel_rss={kern} warnings={n_warn} | execs={len(ex)} fwd={sum(1 for r in ev if r.get('event')=='fwd_patched')} manual_tok={sum(r.get('manual_layer_tokens',0) for r in ex)} sweeps={sum(1 for r in ex if r.get('automated_sweep'))} maxMLX={max([r.get('peak_memory_gb') or 0 for r in ev]+[0])} checks_detail={checks}")
tree_rss=tree[0] if tree and tree[0] else 0
if tree_rss > 32: print(f"!!! {S}: process-tree RSS {tree_rss} GB > 32 GB — tell the user; no intervention !!!")
PY
