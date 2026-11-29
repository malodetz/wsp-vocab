#!/bin/bash
# The evaluator sandbox must (a) allow loopback TCP + unix sockets + multiprocessing.Manager (used by LCB),
# (b) still deny external network, (c) deny writes outside the run dir / temp, allow inside.
set -e
cd "$(dirname "$0")/.."
RUNDIR="$(pwd)/runs/e0_speed"; mkdir -p "$RUNDIR"
sed "s#__RUNDIR__#$RUNDIR#g" src/eval/sb/eval.sb > /tmp/wsp_eval_test.sb
cat > /tmp/wsp_sb_test.py <<'PY'
import multiprocessing, socket, tempfile, os, sys
def main():
    mgr = multiprocessing.Manager(); d = mgr.dict(); d["x"] = 1; assert d["x"] == 1; mgr.shutdown()          # loopback TCP (a)
    s = socket.socket(); s.bind(("127.0.0.1", 0)); s.listen(1); s.close()                                     # loopback bind (a)
    a, b = socket.socketpair(); a.send(b"x"); assert b.recv(1) == b"x"                                       # unix sockets (a)
    p = tempfile.mkdtemp(); open(os.path.join(p, "f"), "w").write("1"); assert os.path.exists(os.path.join(p, "f"))  # temp writes (c)
    s = socket.socket(); s.settimeout(2)
    try:
        s.connect(("1.1.1.1", 80)); print("EXTERNAL NETWORK ALLOWED"); sys.exit(2)
    except OSError:
        pass                                                                                                   # (b)
    try:
        open(os.path.join(os.path.dirname(os.environ["RUNDIR"]), "wsp_should_not_exist.txt"), "w").write("x"); print("OUTSIDE WRITE ALLOWED"); sys.exit(3)
    except OSError:
        pass                                                                                                   # (c)
    open(os.path.join(os.environ["RUNDIR"], "sb_inside.txt"), "w").write("ok"); assert os.path.exists(os.path.join(os.environ["RUNDIR"], "sb_inside.txt"))
    print("sandbox test OK")
if __name__ == "__main__":
    main()
PY
PY_LCB=".venv_lcb/bin/python"; [ -x "$PY_LCB" ] || PY_LCB="$(command -v python3)"
if [ "$(uname)" = "Darwin" ]; then
  RUNDIR="$RUNDIR" sandbox-exec -f /tmp/wsp_eval_test.sb "$PY_LCB" /tmp/wsp_sb_test.py
else
  # Linux / WSL2: the same bubblewrap profile as src/eval/evaluate.sh (needs unprivileged user namespaces)
  RUNDIR="$RUNDIR" bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --ro-bind /tmp/wsp_sb_test.py /tmp/wsp_sb_test.py --bind "$RUNDIR" "$RUNDIR" \
    --unshare-net --unshare-pid --die-with-parent --new-session "$PY_LCB" /tmp/wsp_sb_test.py
fi
rm -f "$RUNDIR/sb_inside.txt"
