#!/bin/bash
# P17 enforcement: every model-holding job (queue jobs, smoke tests, memory tests, editor sessions) runs through this wrapper.
#   bash runs/jobwrap.sh <command...>
#  * GPU/model LOCK: an atomic directory lock runs/gpu.lock (one model-holding process tree at a time; A6 exclusive sessions).
#  * WATCHDOG: while the job runs, every 5 s: abort (SIGTERM to the process group, exit 99, logged) if the job's process
#    tree RSS exceeds the abort threshold or system free memory drops below the floor. Thresholds come from
#    src/guard/meminfo.py (v2 P0): defaults 0.70/0.80/0.90/0.10 x MemTotal for warn/refuse/abort/floor, env overrides
#    WSP_MEM_WARN_GB, WSP_MEM_REFUSE_GB, WSP_WATCHDOG_ABORT_GB, WSP_MEM_FREE_FLOOR_GB (the kernel uses the same module). Never SIGSTOP.
cd "$(dirname "$0")/.."
export LC_ALL=C LANG=C   # decimal point in vm_stat/awk conversions (a RU locale printed "43,5" and broke the comparison)
LOCK=runs/gpu.lock; LOG="${WSP_JOBWRAP_LOG:-runs/watchdog.log}"
# single source of truth for the thresholds (stdlib python3; fails loudly if it cannot be derived)
eval "$(python3 -m src.guard.meminfo --sh)" || { echo "jobwrap: cannot derive memory thresholds from src/guard/meminfo.py" >&2; exit 97; }
# system memory available for new allocations: MemAvailable on Linux (v2), vm_stat free+inactive+speculative on Darwin (v1)
free_gb() {
  if [ -r /proc/meminfo ]; then awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo
  else vm_stat | awk -v ps="$(sysctl -n hw.pagesize)" '/Pages free/{f=$3} /Pages inactive/{i=$3} /Pages speculative/{s=$3} END{gsub(/\./,"",f);gsub(/\./,"",i);gsub(/\./,"",s); printf "%.1f", (f+i+s)*ps/1e9}'; fi
}
acquire() {
  while true; do
    if mkdir "$LOCK" 2>/dev/null; then echo "$$ $*" > "$LOCK/owner"; return 0; fi
    holder=$(awk '{print $1}' "$LOCK/owner" 2>/dev/null)
    if [ -n "$holder" ] && ! kill -0 "$holder" 2>/dev/null; then echo "[$(date -u +%FT%TZ)] stale lock (holder $holder dead) removed" >> "$LOG"; rm -rf "$LOCK"; continue; fi
    sleep 5
  done
}
sync -f "$(pwd)" 2>&1 || true   # P36: flush dirty page cache (large exports/copies) so MemAvailable reflects reality for the watchdog; P65: repo filesystem only (a global sync hangs on a stuck 9p flush)
acquire
trap 'rm -rf "$LOCK"' EXIT
python3 -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' "$@" & PID=$!
# wait until the job leads its OWN process group (setsid races); never signal a group the job does not lead
pgid=""
for i in $(seq 1 40); do
  if ! kill -0 $PID 2>/dev/null; then pgid="$PID"; break; fi   # job already finished
  pgid=$(ps -o pgid= -p $PID 2>/dev/null | tr -d ' '); [ "$pgid" = "$PID" ] && break; sleep 0.25
done
if [ "$pgid" != "$PID" ] && kill -0 $PID 2>/dev/null; then echo "[$(date -u +%FT%TZ)] could not isolate pgid for pid=$PID (pgid=$pgid); job killed" >> "$LOG"; kill -TERM $PID 2>/dev/null; rm -rf "$LOCK"; exit 98; fi
echo "[$(date -u +%FT%TZ)] job start pid=$PID pgid=$pgid free=$(free_gb)GB thresholds(mem_total=${WSP_MEM_TOTAL_GB}GB: rss_abort=${WSP_WATCHDOG_ABORT_GB} free_floor=${WSP_MEM_FREE_FLOOR_GB}) :: $*" >> "$LOG"
while kill -0 $PID 2>/dev/null; do
  sleep 5
  rss=$(ps -axo rss,pgid | awk -v g="$pgid" '$2==g {s+=$1} END{printf "%.1f", s/1048576}')
  fr=$(free_gb)
  reason=""
  awk -v r="$rss" -v t="$WSP_WATCHDOG_ABORT_GB" 'BEGIN{exit !(r>t)}' && reason="process tree RSS ${rss}GB > ${WSP_WATCHDOG_ABORT_GB}GB"
  awk -v f="$fr" -v t="$WSP_MEM_FREE_FLOOR_GB" 'BEGIN{exit !(f<t)}' && reason="${reason:+$reason; }system free ${fr}GB < ${WSP_MEM_FREE_FLOOR_GB}GB"
  if [ -n "$reason" ]; then
    echo "[$(date -u +%FT%TZ)] ABORT pid=$PID reason=$reason :: $*" >> "$LOG"
    kill -TERM -- -$pgid 2>/dev/null; sleep 5; kill -KILL -- -$pgid 2>/dev/null
    wait $PID 2>/dev/null; exit 99
  fi
done
wait $PID; rc=$?
echo "[$(date -u +%FT%TZ)] job end pid=$PID rc=$rc free=$(free_gb)GB :: $*" >> "$LOG"
exit $rc
