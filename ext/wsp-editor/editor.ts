/**
 * wsp-editor — EDITOR SIDE (SPEC §8.1). Loaded ONLY into the isolated child pi process:
 *
 *   pi --mode json -p --no-session --tools wsp_python,wsp_check,wsp_submit --no-extensions -e editor.ts ...
 *
 * Registers exactly three tools and relays them to the Python kernel (src/guard/kernel.py) over JSON-RPC.
 * The child has no bash/read/write: the orchestrator restricts the tool set on the command line; this file
 * additionally blocks any other tool call via the tool_call event (defence in depth).
 * Configuration comes from WSP_* environment variables written by the orchestrator (session.mjs).
 */
import { type ExtensionAPI, isToolCallEventType } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { spawn, spawnSync, type ChildProcess } from "node:child_process";
import { createInterface } from "node:readline";
import { appendFileSync, existsSync } from "node:fs";
import { join } from "node:path";
import { wrapKernel } from "./sandbox.mjs";
import { budgetWouldStop } from "./session.mjs";

type Pending = { resolve: (v: unknown) => void; reject: (e: Error) => void; timer: NodeJS.Timeout };

const ENV = process.env;
const SESSION_DIR = ENV.WSP_SESSION_DIR ?? "";
const KERNEL_STUB = ENV.WSP_KERNEL_STUB === "1";
// v2 fix: one source of truth for check durations and the time limit (v1 used DUR_MIN.probe / DUR_MIN.mini, which do not
// exist -> "~undefined min" in the tool description, and a 90-minute fallback that contradicted the 150-minute brief)
const DUR_MIN: { probe_min: string; mini_min: string } = {
  probe_min: "5-10",
  mini_min: "10-15",
  ...(ENV.WSP_CHECK_DURATIONS ? JSON.parse(ENV.WSP_CHECK_DURATIONS) : {}),
};
const LIMIT_MIN = Number(ENV.WSP_TIME_LIMIT_MIN ?? "150");
// P8' Step 4 (D57): task 'loop' = S2 loop-edit session on the CPU-only loop kernel (src/guard/loop_kernel.py); one check kind ('screen'),
// run orchestrator-side by tools/loop_screen.sh (export -> SGLang + DSpark -> SELECT-FIT subset -> evaluator) and scored by eval_screen.
const TASK = ENV.WSP_TASK ?? "vocab";
const LOOP = TASK === "loop";
const SCREEN_MIN = (DUR_MIN as any).screen_min ?? "12-15";

export default function (pi: ExtensionAPI) {
  let kernel: ChildProcess | null = null;
  let nextId = 1;
  const pending = new Map<number, Pending>();
  const toolLog = (rec: Record<string, unknown>) => {
    if (!SESSION_DIR) return;
    try {
      appendFileSync(join(SESSION_DIR, "tools_log.jsonl"), JSON.stringify({ t: Date.now(), ...rec }) + "\n");
    } catch {
      /* ignore */
    }
  };

  // The parent sees usage over stdout; pi can request the next turn before the parent reacts.
  // Enforce the same estimate in-process, before any further provider request.
  let sessionSpent = 0;
  let budgetBlocked = false;
  const sessionCap = Number(ENV.WSP_SESSION_USD_CAP ?? Infinity);
  const priorSpend = Number(ENV.WSP_LEDGER_USD_BEFORE ?? 0);
  const globalCap = Number(ENV.WSP_GLOBAL_USD_CAP ?? Infinity);
  pi.on("message_end", (event) => {
    if (event.message.role !== "assistant") return;
    const cost = Number(event.message.usage?.cost?.total ?? 0);
    if (!Number.isFinite(cost) || cost < 0) {
      budgetBlocked = true;
      return;
    }
    sessionSpent += cost;
    budgetBlocked ||= budgetWouldStop(sessionSpent, cost, sessionCap, priorSpend + sessionSpent, globalCap);
  });
  pi.on("before_provider_request", async (_event, ctx) => {
    if (!budgetBlocked && (!SESSION_DIR || !existsSync(join(SESSION_DIR, "ABORT")))) return;
    // Let the real kernel's five-second watcher record its fallback while provider calls are blocked.
    if (!KERNEL_STUB && kernel && kernel.exitCode === null && kernel.signalCode === null) {
      const deadline = Date.now() + 6_000;
      while (Date.now() < deadline && !existsSync(join(SESSION_DIR, "AUTO_SUBMIT.json"))) {
        await new Promise((resolve) => setTimeout(resolve, 150));
      }
    }
    ctx.abort();
    throw new Error("WSP session budget stop; no further provider requests");
  });

  async function request(method: string, params: Record<string, unknown>, timeoutMs = 60 * 60 * 1000): Promise<any> {
    if (KERNEL_STUB) return stubRequest(method, params);
    if (!kernel || kernel.exitCode !== null) throw new Error("kernel is not running");
    const id = nextId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        pending.delete(id);
        reject(new Error(`kernel request ${method} timed out after ${timeoutMs / 1000}s`));
      }, timeoutMs);
      pending.set(id, { resolve, reject, timer });
      kernel!.stdin!.write(JSON.stringify({ id, method, params }) + "\n");
    });
  }

  // ------------------------------------------------------------------ self-test stub (no Python, no GPU)
  const stubState = { checks: 0, execs: 0 };
  async function stubRequest(method: string, params: Record<string, unknown>): Promise<any> {
    const budget = Number(ENV.WSP_CHECK_BUDGET ?? "10");
    if (method === "exec") {
      stubState.execs++;
      return { ok: true, stdout: `[stub kernel] executed ${String(params.code).length} chars`, guard_triggers: [], elapsed_s: 0.1, timed_out: false, forwards_in_call: 0, automated_sweep: false, minutes_left: 60, checks_left: budget - stubState.checks, forwards_left: 300 };
    }
    if (method === "eval_screen" && LOOP) {
      stubState.checks++;
      return { ok: true, kind: "screen", minutes_left: 60, checks_left: budget - stubState.checks, elapsed_s: 600, destructive: false, metrics: { stub: true, n: 48, pass: 27, forwards_per_solve: 4000, loop_share_loopers: 0.2, tau_pooled: 4.8, reference: { pass: 27 } } };
    }
    if (method === "check") {
      if (stubState.checks >= budget) return { ok: false, error: `check budget exhausted (0 of ${budget} left)` };
      if (LOOP) {
        if (params.kind !== "screen") return { ok: false, error: "kind must be 'screen'" };
        return { ok: true, kind: "screen", pending_eval: `${SESSION_DIR}/checks/stub_screen_${stubState.checks + 1}`, check_dir: `${SESSION_DIR}/checks/stub_screen_${stubState.checks + 1}`, minutes_left: 60, checks_left: budget - stubState.checks, elapsed_s: 1 };
      }
      stubState.checks++;
      return { ok: true, kind: params.kind, minutes_left: 60, checks_left: budget - stubState.checks, forwards_left: 300, elapsed_s: 1, metrics: { stub: true, emit_recall: 0.5, "pass@1": 0.4, drift_old_KL_mean: 0, control_nll_delta: 0, side_effects: false }, check_dir: `${SESSION_DIR}/checks/stub_${stubState.checks}` };
    }
    if (method === "submit") return { ok: true, patch_dir: `${SESSION_DIR}/patch`, notes: `${SESSION_DIR}/NOTES.md`, checks_used: stubState.checks, minutes_left: 60, checks_left: budget - stubState.checks, forwards_left: 300 };
    if (method === "state") return { ok: true, checks_left: budget - stubState.checks, n_exec: stubState.execs };
    throw new Error(`unknown method ${method}`);
  }

  function startKernel() {
    if (KERNEL_STUB || kernel) return;
    const py = ENV.WSP_PYTHON ?? "python";
    const args = LOOP
      ? [ENV.WSP_KERNEL ?? "src/guard/loop_kernel.py", "--session", ENV.WSP_SESSION_ID ?? "session", "--check-budget", ENV.WSP_CHECK_BUDGET ?? "10", "--time-limit-min", String(LIMIT_MIN)]
      : [
      ENV.WSP_KERNEL ?? "src/guard/kernel.py",
      "--session", ENV.WSP_SESSION_ID ?? "session",
      "--scope", ENV.WSP_SCOPE ?? "S1",
      "--check-budget", ENV.WSP_CHECK_BUDGET ?? "10",
      "--tokens", ENV.WSP_TOKENS ?? "",
      "--time-limit-min", String(LIMIT_MIN),
    ];
    if (ENV.WSP_START_PATCH && !LOOP) args.push("--start-patch", ENV.WSP_START_PATCH);
    let wrapped: { cmd: string; args: string[]; kind: string };
    try {
      wrapped = wrapKernel({ py, args, sessionDir: SESSION_DIR, root: ENV.WSP_ROOT ?? process.cwd(), stub: KERNEL_STUB });
    } catch (e) {
      toolLog({ kernel_sandbox_error: String(e) });
      throw e;
    }
    toolLog({ kernel_sandbox: wrapped.kind });
    const cmd = wrapped.cmd;
    const cmdArgs = wrapped.args;
    kernel = spawn(cmd, cmdArgs, { cwd: ENV.WSP_ROOT ?? process.cwd(), env: { ...process.env, PYTHONUNBUFFERED: "1" }, stdio: ["pipe", "pipe", "pipe"] });
    kernel.on("error", (err) => {
      toolLog({ kernel_spawn_error: String(err) });
      for (const p of pending.values()) {
        clearTimeout(p.timer);
        p.reject(new Error(`kernel spawn error: ${err}`));
      }
      pending.clear();
    });
    kernel.stderr!.on("data", (d: Buffer) => {
      try {
        appendFileSync(join(SESSION_DIR, "kernel_stderr.log"), d);
      } catch {
        /* ignore */
      }
    });
    const rl = createInterface({ input: kernel.stdout! });
    rl.on("line", (line) => {
      let msg: any;
      try {
        msg = JSON.parse(line);
      } catch {
        return;
      }
      toolLog({ kernel: msg });
      const id = typeof msg.id === "number" ? msg.id : null;
      if (id !== null && pending.has(id)) {
        const p = pending.get(id)!;
        clearTimeout(p.timer);
        pending.delete(id);
        p.resolve(msg);
      }
    });
    kernel.on("exit", (code, signal) => {
      toolLog({ kernel_exit: code, signal });
      for (const p of pending.values()) {
        clearTimeout(p.timer);
        p.reject(new Error(`kernel exited (code ${code}, signal ${signal})`));
      }
      pending.clear();
    });
  }

  function stopKernel() {
    if (!kernel) return;
    try {
      kernel.stdin!.write(JSON.stringify({ id: 0, method: "shutdown" }) + "\n");
    } catch {
      /* ignore */
    }
    setTimeout(() => {
      if (kernel && kernel.exitCode === null) kernel.kill("SIGTERM");
    }, 3000).unref();
  }

  // ------------------------------------------------------------------ time-budget warnings (method-neutral)
  // The editor cannot see the clock; without warnings it may spend the whole session on analysis
  // (dry run ed-glm-1: 62 turns of offline analysis, no check, no submit). Warn at 50 % and 83 % of the limit.
  const START_TS = Number(ENV.WSP_START_TS ?? String(Date.now()));
  const warned = new Set<number>();
  const timeTimer = setInterval(() => {
    const elapsedMin = (Date.now() - START_TS) / 60000;
    const leftMin = Math.round(LIMIT_MIN - elapsedMin);
    const DUR = DUR_MIN;
    for (const frac of [0.5, 0.75, 0.9]) {
      const at = LIMIT_MIN * frac;
      if (elapsedMin >= at && !warned.has(frac)) {
        warned.add(frac);
        const msg = frac >= 0.9
          ? (LOOP
            ? `TIME: about ${leftMin} minutes left (${LIMIT_MIN}-minute session). Submit now: call wsp_submit with your best patch immediately (the last patch whose screen check was not destructive is auto-submitted at the time limit, flagged auto_submitted; an explicit submit is better).`
            : `TIME: about ${leftMin} minutes left (${LIMIT_MIN}-minute session). Submit now: call wsp_submit with your best patch immediately (the last patch that passed a probe check WITHOUT the side-effect flag is auto-submitted at the time limit, flagged auto_submitted; an explicit submit is better).`)
          : LOOP
            ? `Time check: about ${leftMin} minutes of the ${LIMIT_MIN}-minute session remain. A screen check takes ~${SCREEN_MIN} min (export + server + 48 problems + evaluator). Plan to call wsp_submit before the end; an unsubmitted session counts as no result.`
            : `Time check: about ${leftMin} minutes of the ${LIMIT_MIN}-minute session remain. A probe check takes ~${DUR.probe_min} min, a mini check ~${DUR.mini_min} min. Plan to call wsp_submit before the end; an unsubmitted session counts as no result.`;
        pi.sendMessage({ customType: "wsp-time", content: msg, display: false }, { triggerTurn: true, deliverAs: "steer" });
        toolLog({ time_warning: frac, leftMin });
      }
    }
  }, 30_000);
  timeTimer.unref();

  // ------------------------------------------------------------------ lifecycle
  pi.on("session_start", async () => {
    if (!SESSION_DIR) {
      // loaded outside an orchestrator-started session (e.g. pi -e for inspection): do not spawn anything
      return;
    }
    startKernel();
    pi.sendMessage(
      {
        customType: "wsp-kernel",
        content: LOOP
          ? "Loop-edit kernel started (CPU-only; no model copy). Call wsp_python with code `print(describe_namespace())`, then look at `screen_info` and `loop_info['step2']['layers']`."
          : "Kernel started. Call wsp_python with code `print(describe_namespace())` to list the preloaded objects if unsure.",
        display: false,
      },
      { triggerTurn: false, deliverAs: "nextTurn" },
    );
  });
  pi.on("session_shutdown", async () => {
    clearInterval(timeTimer);
    stopKernel();
  });

  // defence in depth: only the three editor tools may execute in this process
  const ALLOWED = new Set(["wsp_python", "wsp_check", "wsp_submit"]);
  pi.on("tool_call", async (event) => {
    if (!ALLOWED.has(event.toolName)) {
      toolLog({ blocked_tool: event.toolName });
      return { block: true, reason: `tool '${event.toolName}' is not available in the editor session`, terminate: false };
    }
    return undefined;
  });

  const MAX_OUT = 6000;
  const text = (obj: unknown) => {
    let t = JSON.stringify(obj);
    if (t.length > MAX_OUT) t = t.slice(0, MAX_OUT) + ` …[truncated: ${t.length - MAX_OUT} characters omitted; keep outputs under ${MAX_OUT} characters]`;
    return { type: "text" as const, text: t };
  };

  pi.registerTool({
    name: "wsp_python",
    label: "wsp_python",
    description: LOOP
      ? "Execute Python code in the persistent sandboxed kernel (CPU-only; working directory: your sandbox; wall limit 300 s per call, state kept on timeout). Preloaded: weights(name) (fp32 numpy copy of a transformer-block weight; names/shapes in tensor_catalogue), loop_info (P7' Step 1 loop statistics and labels of the greedy SELECT answers; Step 2 loop directions u_L/u_P per residual position, HOLD separability per layer, writer column scores; drafter tap layers), select_answer(qid), screen_info, write_patch(out_dir, edits=[{tensor, indices, values}]), np, math, json. Start with print(describe_namespace()). No training, no gradients, no solver-based fitting (blocked); no file access, no network."
      : "Execute Python code in the persistent sandboxed kernel (working directory: your sandbox; wall limit 300 s per call, state kept on timeout). Preloaded: base (original model), tok (patched tokenizer), data (SELECT and DEV-EDIT), start_rows, baseline_probe, acts/hidden_states(texts, layers), logits(texts, ids|top_k), seq_positions(), get_text(), fwd_patched(patch, texts) (SELECT texts only, 300 calls/session, <=64 texts), write_patch(...), E, np and the backend array module (mx/nn on the MLX backend, torch on the CUDA backend). Start with print(describe_namespace()). Gradients/optimisers/solvers are blocked by the no-train guard.",
    parameters: Type.Object({ code: Type.String({ description: "Python source to execute" }) }),
    async execute(_id, params) {
      const r = await request("exec", { code: params.code });
      toolLog({ tool: "wsp_python", ok: r.ok, error: r.error, guard_triggers: r.guard_triggers, code: params.code });
      return { content: [text(r)], details: { ok: r.ok, guard_triggers: r.guard_triggers ?? [], elapsed_s: r.elapsed_s }, isError: r.ok === false };
    },
  });

  pi.registerTool({
    name: "wsp_check",
    label: "wsp_check",
    description: LOOP
      ? `The ONLY way to measure your edit: kind='screen' exports the patched checkpoint, serves it with SGLang + the DSpark drafter and runs the fixed SELECT-FIT screen subset (48 problems = 24 answers the original model loops in + 24 clean ones; cap 24,576 generated tokens; greedy). It returns pass, target forwards per solve (the primary metric: DSpark verify steps over all 48 problems / passes), loop share on the looper half, tau (committed tokens per target forward), truncation, next to the original model's reference numbers on the same subset (screen_info.reference_A0). ~${SCREEN_MIN} min. Each successful check costs 1 of your budget; every response carries checks_left and minutes_left. patch_path is relative to your sandbox.`
      : `The ONLY way to run the model with your patch applied on DEV-EDIT. kind='probe': teacher-forced diagnostics (per-token calib_out, emit_recall, emit_fp, KL_in, top1_in, drift_old, CONTROL NLL change with a side-effect flag) — ~${DUR_MIN.probe_min} min. kind='mini': greedy generation on 15 fixed DEV-EDIT problems (pass@1, token saving vs the original model, use_rate, syntax) — ~${DUR_MIN.mini_min} min; use it at most twice. Each successful check costs 1 of your budget; every response carries checks_left, minutes_left, forwards_left. patch_path is relative to your sandbox.`,
    parameters: Type.Object({
      patch_path: Type.String({ description: "patch directory written with write_patch(), relative to the sandbox" }),
      kind: LOOP ? Type.Union([Type.Literal("screen")]) : Type.Union([Type.Literal("probe"), Type.Literal("mini")]),
    }),
    async execute(_id, params) {
      let r = await request("check", { patch_path: params.patch_path, kind: params.kind });
      if (LOOP && r.pending_eval && KERNEL_STUB) {
        r = await request("eval_screen", { check_dir: r.pending_eval });  // self-test only: the stub kernel scores the screen itself
      } else if (LOOP && r.pending_eval) {
        // P8' Step 4: the screen needs a GPU server -> orchestrator side (outside the kernel's sandbox), then eval_screen scores + charges it
        const t0 = Date.now();
        const sv = spawnSync("bash", [join(ENV.WSP_ROOT ?? process.cwd(), "tools", "loop_screen.sh"), ENV.WSP_SESSION_ID ?? "session", r.pending_eval], { cwd: ENV.WSP_ROOT ?? process.cwd(), encoding: "utf8", timeout: 50 * 60 * 1000 });
        toolLog({ tool: "wsp_check", kind: "screen", loop_screen_exit: sv.status, loop_screen_s: (Date.now() - t0) / 1000, stderr_tail: (sv.stderr || "").slice(-400) });
        r = sv.status === 0
          ? await request("eval_screen", { check_dir: r.pending_eval })
          : { ok: false, error: `screen check failed outside the kernel (exit ${sv.status ?? sv.error?.message}); see the orchestrator log; no check charged`, check_dir: r.check_dir, checks_left: r.checks_left, minutes_left: r.minutes_left };
        r.screen_s = (Date.now() - t0) / 1000;
      }
      if (params.kind === "mini" && r.pending_eval) {
        // P19: the stock evaluator cannot run inside the kernel's sandbox (no fork/exec/network there): run it here
        const t0 = Date.now();
        const ev = spawnSync("bash", [join(ENV.WSP_ROOT ?? process.cwd(), "src", "eval", "evaluate.sh"), r.pending_eval, "12", "6"], { cwd: ENV.WSP_ROOT ?? process.cwd(), encoding: "utf8", timeout: 20 * 60 * 1000 });
        toolLog({ tool: "wsp_check", kind: "mini", evaluator_exit: ev.status, evaluator_s: (Date.now() - t0) / 1000, stderr_tail: (ev.stderr || "").slice(-400) });
        if (ev.status === 0) {
          r = await request("eval_mini", { run_dir: r.pending_eval });
        } else {
          r = { ok: false, error: `mini evaluator failed (${ev.error?.message ?? `exit ${ev.status}`}); no check charged`, check_dir: r.check_dir, checks_left: r.checks_left, minutes_left: r.minutes_left, forwards_left: r.forwards_left };
        }
        r.evaluator_s = (Date.now() - t0) / 1000;
      }
      toolLog({ tool: "wsp_check", kind: params.kind, ok: r.ok, error: r.error, checks_left: r.checks_left, metrics: r.metrics });
      if (r.ok === false && /budget exhausted/.test(String(r.error ?? ""))) {
        pi.sendMessage(
          {
            customType: "wsp-budget",
            content: "Check budget exhausted: no further checks are possible. Call wsp_submit now with your best patch (patch_path, notes_path).",
            display: false,
          },
          { triggerTurn: false, deliverAs: "nextTurn" },
        );
      }
      return { content: [text(r)], details: r, isError: r.ok === false };
    },
  });

  pi.registerTool({
    name: "wsp_submit",
    label: "wsp_submit",
    description: LOOP
      ? "Submit the final patch (directory written with write_patch(), relative to the sandbox) and your NOTES.md (relative path in the sandbox; optional). NOTES.md must describe: the mechanism you expected, what you changed (tensors, columns, how the values were computed) and why, which screen checks you ran with their numbers, what you expect on unseen problems. After submitting, stop."
      : "Submit the final patch (directory written with write_patch(), relative to the sandbox) and your NOTES.md (relative path in the sandbox). NOTES.md must describe: the mechanism you found, what you changed and why, which checks you ran, what you expect on unseen data, what did not work. After submitting, stop.",
    parameters: Type.Object({
      patch_path: Type.String(),
      notes_path: Type.Optional(Type.String()),
    }),
    async execute(_id, params) {
      const r = await request("submit", { patch_path: params.patch_path, notes_path: params.notes_path });
      toolLog({ tool: "wsp_submit", ok: r.ok, error: r.error, patch_dir: r.patch_dir });
      return { content: [text(r)], details: r, isError: r.ok === false };
    },
  });
}
