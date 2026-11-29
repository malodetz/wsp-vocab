#!/bin/bash
# Sequential GPU job queue (P17): every job line of runs/queue.txt runs through runs/jobwrap.sh (lock + watchdog).
# Lines not yet in runs/queue_done.txt are run in file order; runs/queue.pause pauses between jobs (A6). Never SIGSTOP.
cd "$(dirname "$0")/.."
while true; do
  next=""
  while IFS= read -r line; do
    [[ -z "$line" || "$line" == \#* ]] && continue
    if ! grep -qxF -- "$line" runs/queue_done.txt 2>/dev/null; then next="$line"; break; fi
  done < runs/queue.txt
  if [[ -z "$next" ]]; then sleep 60; continue; fi
  [ -f runs/queue.pause ] && { sleep 30; continue; }
  echo "[$(date -u +%FT%TZ)] START $next" >> runs/queue.log
  bash runs/jobwrap.sh bash -c "$next" >> runs/queue.log 2>&1; rc=$?
  echo "[$(date -u +%FT%TZ)] END rc=$rc $next" >> runs/queue.log
  echo "$next" >> runs/queue_done.txt
done
