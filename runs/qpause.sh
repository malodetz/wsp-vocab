#!/bin/bash
# A6 (amendment v1.2): block while runs/queue.pause exists. Prefix every queue job with this script; the queue is
# serial, so a job (incl. an editor session) has the GPU exclusively. Never pause with SIGSTOP (P16).
cd "$(dirname "$0")/.."
while [ -f runs/queue.pause ]; do sleep 30; done
