#!/bin/bash
# Read-only sampler (user request 2026-11-29): appends the running job's process-tree RSS and system free memory to
# runs/watchdog.log every 60 s. Never signals anything. Stops when the job's process group is gone.
# v2 P0: system free = MemAvailable on Linux (same rule as runs/jobwrap.sh), vm_stat on Darwin.
cd "$(dirname "$0")/.."; export LC_ALL=C LANG=C
pgid="$1"
free_gb() {
  if [ -r /proc/meminfo ]; then awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo
  else vm_stat | awk -v ps="$(sysctl -n hw.pagesize)" '/Pages free/{f=$3} /Pages inactive/{i=$3} /Pages speculative/{s=$3} END{gsub(/\./,"",f);gsub(/\./,"",i);gsub(/\./,"",s); printf "%.1f", (f+i+s)*ps/1e9}'; fi
}
while ps -axo pgid | grep -q " *$pgid\$"; do
  rss=$(ps -axo rss,pgid | awk -v g="$pgid" '$2==g {s+=$1} END{printf "%.1f", s/1048576}')
  echo "[$(date -u +%FT%TZ)] sample pgid=$pgid process_tree_rss=${rss}GB free=$(free_gb)GB" >> runs/watchdog.log
  sleep 60
done
echo "[$(date -u +%FT%TZ)] sampler stop pgid=$pgid" >> runs/watchdog.log
