/**
 * wsp-editor — platform sandbox for the EDITOR KERNEL (SPEC v2 §9.3; v1 problems P10/P18/P19).
 *
 *   macOS        : sandbox-exec with src/eval/sb/kernel.sb (no network, no fork/exec except the interpreter,
 *                  writes confined to the session directory and temp dirs) — unchanged from v1.
 *   Linux / WSL2 : bubblewrap — read-only root, writable session directory and private /tmp, no network
 *                  (--unshare-net), own PID namespace, dies with the parent. /dev is bind-mounted as-is so that
 *                  CUDA works (/dev/nvidia* on Linux, /dev/dxg + /usr/lib/wsl on WSL2).
 *                  bubblewrap cannot forbid fork/exec; the Python-level guard (src/guard/guard.py: no os/subprocess/
 *                  socket imports, no gradients/optimisers/solvers) remains the line of defence for that.
 *   otherwise    : refuse, unless WSP_ALLOW_UNSANDBOXED=1 (self-test / stub only).
 *
 * Returns { cmd, args, kind } for child_process.spawn.
 */
import { existsSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { join } from "node:path";

export function which(bin) {
  try {
    return execFileSync("sh", ["-c", `command -v ${bin}`], { encoding: "utf8" }).trim() || null;
  } catch {
    return null;
  }
}

export function wrapKernel({ py, args, sessionDir, root, stub = false }) {
  if (stub || process.env.WSP_ALLOW_UNSANDBOXED === "1") return { cmd: py, args, kind: "none" };
  if (process.platform === "darwin") {
    const pyReal = realpathSync(py);
    const profile = join(sessionDir, "kernel.sb");
    const tpl = readFileSync(join(root, "src", "eval", "sb", "kernel.sb"), "utf8")
      .replaceAll("__RUNDIR__", sessionDir)
      .replaceAll("__PY__", pyReal)
      .replaceAll("__PYROOT__", pyReal.slice(0, pyReal.lastIndexOf("/")));
    writeFileSync(profile, tpl);
    return { cmd: "sandbox-exec", args: ["-f", profile, py, ...args], kind: "seatbelt" };
  }
  if (process.platform === "linux") {
    const bwrap = which("bwrap");
    if (!bwrap) throw new Error("bubblewrap (bwrap) not found: install it (sudo apt install bubblewrap) or set WSP_ALLOW_UNSANDBOXED=1 for stub runs only");
    const extraRw = (process.env.WSP_SANDBOX_EXTRA_RW ?? "").split(":").filter((p) => p && existsSync(p));
    const bw = [
      "--ro-bind", "/", "/",
      "--dev-bind", "/dev", "/dev",
      "--proc", "/proc",
      "--tmpfs", "/tmp",
      "--bind", sessionDir, sessionDir,
      ...extraRw.flatMap((p) => ["--bind", p, p]),
      "--unshare-net", "--unshare-pid", "--die-with-parent", "--new-session",
      "--setenv", "WSP_SANDBOX", "bwrap",
      py, ...args,
    ];
    return { cmd: bwrap, args: bw, kind: "bwrap" };
  }
  throw new Error(`no kernel sandbox for platform ${process.platform}; set WSP_ALLOW_UNSANDBOXED=1 for stub runs only`);
}
