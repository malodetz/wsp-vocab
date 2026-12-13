/**
 * wsp-editor — ORCHESTRATOR SIDE (SPEC §8.1). Spawns the isolated editor pi process, reads its JSON event
 * stream, appends every model response to LEDGER.csv, writes sessions/<id>/transcript.jsonl and enforces
 * usd_cap (predictive: abort when the next turn would exceed it), the session time limit and the global hard stop
 * (WSP_GLOBAL_USD_CAP). Used by cli.mjs (bash) and
 * index.ts (the wsp_session_start tool); the code path is identical.
 */
import { spawn, spawnSync } from "node:child_process";
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { randomUUID } from "node:crypto";

export const ROOT = resolve(process.env.WSP_ROOT ?? fileURLToPath(new URL("../..", import.meta.url)));
// v2: pi builds differ (the v1 Mac build had --no-mcp, upstream 0.74 does not); pass optional flags only if supported.
const piBinary = () => process.env.WSP_PI_BIN ?? process.env.PI_BIN ?? "pi";
const helpByBinary = new Map();
export function piSupports(flag) {
  const bin = piBinary();
  if (!helpByBinary.has(bin)) {
    helpByBinary.set(bin, spawnSync(bin, ["--help"], { encoding: "utf8", timeout: 10_000 }).stdout ?? "");
  }
  return helpByBinary.get(bin).includes(flag);
}
export const ledgerPath = () => process.env.WSP_LEDGER ?? join(ROOT, "LEDGER.csv");
// v2: the global hard stop is per ledger and configurable (v1: 90 USD, 34.80 USD spent, archived in docs/v1/LEDGER_v1.csv)
export const GLOBAL_HARD_STOP_USD = Number(process.env.WSP_GLOBAL_USD_CAP ?? 90);

export function ledgerCumulativeUsd() {
  const LEDGER = ledgerPath();
  if (!existsSync(LEDGER)) return 0;
  let sum = 0;
  const [header, ...lines] = readFileSync(LEDGER, "utf8").trim().split(/\r?\n/);
  if (!header) return 0;
  if (header !== HEADER) throw new Error("Invalid ledger header");
  for (const line of lines) {
    if (!line.trim()) continue;
    const cols = line.split(",");
    if (cols.length !== 8 || cols[6].trim() === "" || !Number.isFinite(Number(cols[6])) || Number(cols[6]) < 0) {
      throw new Error("Invalid cost entry in ledger; refusing to start or continue");
    }
    sum += Number(cols[6]);
  }
  return sum;
}

const HEADER = "timestamp,session_id,model,input_tokens,cached_tokens,output_tokens,usd,cumulative_usd";
export function appendLedger({ session_id, model, input_tokens, cached_tokens, output_tokens, usd }) {
  const path = ledgerPath();
  if (!existsSync(path) || readFileSync(path, "utf8").trim() === "") writeFileSync(path, HEADER + "\n");
  const cum = ledgerCumulativeUsd() + usd;
  const row = [new Date().toISOString(), session_id, model, input_tokens, cached_tokens, output_tokens, usd, cum].join(",");
  appendFileSync(ledgerPath(), row + "\n");
  return cum;
}

export function generateSessionId(prefix = "s") {
  const d = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  return `${prefix}_${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}_${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}_${randomUUID().slice(0, 8)}`;
}

export function sessionDirectory(id) {
  if (typeof id !== "string" || !/^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$/.test(id)) throw new Error("Invalid session ID");
  return join(ROOT, "sessions", id);
}

export function checkDurations() {
  const durations = { probe_min: "5-10", mini_min: "10-15", screen_min: "12-15" };
  try {
    const measured = JSON.parse(readFileSync(join(ROOT, "runs", "check_durations.json"), "utf8"));
    for (const key of Object.keys(durations)) {
      if (typeof measured?.[key] === "number" && measured[key] > 0) durations[key] = String(measured[key]);
      else if (typeof measured?.[key] === "string" && /^\d+(\.\d+)?(-\d+(\.\d+)?)?$/.test(measured[key])) durations[key] = measured[key];
    }
  } catch { /* unmeasured */ }
  return durations;
}

export function validateSessionOptions({ editor_model, scope, check_budget, usd_cap, time_limit_min, session_id, tokens, stub, task = "vocab" }) {
  sessionDirectory(session_id);
  if (!['vocab', 'loop'].includes(task)) throw new Error("task must be 'vocab' or 'loop'");
  if (typeof editor_model !== "string" || !/^[A-Za-z0-9][^\s,]*$/.test(editor_model) || editor_model === "true") throw new Error("A valid --editor-model is required");
  if (!["S0", "S1", "S2"].includes(scope)) throw new Error("Implemented scopes: S0, S1, S2. S1u and S-D are not implemented.");
  if (!Number.isSafeInteger(check_budget) || check_budget < 1) throw new Error("Check budget must be a positive integer");
  if (!Number.isFinite(time_limit_min) || time_limit_min <= 0 || time_limit_min * 60_000 > 2 ** 31 - 1) throw new Error("Invalid time limit in minutes");
  if (!Number.isFinite(usd_cap) || usd_cap < 0) throw new Error("Session cap must be a nonnegative finite number");
  if (!Number.isFinite(GLOBAL_HARD_STOP_USD) || GLOBAL_HARD_STOP_USD < 0) throw new Error("WSP_GLOBAL_USD_CAP must be a nonnegative finite number");
  if (!stub && task !== "loop" && (!tokens || tokens === "true")) throw new Error("--tokens is required even with a custom brief");
  if (task === "loop" && scope !== "S2") throw new Error("the loop task is an S2 (body-edit) session: pass --scope S2");
}

export function budgetWouldStop(spent, lastTurn, sessionCap, total, globalCap) {
  return spent + 1.15 * lastTurn > sessionCap || total + 1.15 * lastTurn > globalCap;
}

export function formatTaskBrief({ model_facts, n_tokens, init, scope, check_budget, hint, time_limit_min = 150, durations = checkDurations(), extra_findings = null, harness_notes = null, base_text = null,
  start_note = null, focus = null, findings_text = null, min_use_rate = 0.30, max_drop_pp = 2 }) {
  const envLines = Object.entries(model_facts?.environment.objects ?? {}).map(([k, v]) => `  - ${k}: ${v}`).join("\n");
  const brief = base_text === null ? `You are editing the weights of a language model directly (weight-space programming). Gradients, optimisers and
solver-based fitting are forbidden and blocked (no-train guard, static and dynamic). You decide the values yourself.

Target: ${model_facts.model}, ${model_facts.n_params} parameters, d=${model_facts.d}, vocabulary V=${model_facts.V}, embedding weights ${model_facts.tied}.
${n_tokens} tokens have been added to the vocabulary (new IDs V..V+${n_tokens - 1}); each replaces a sequence of old tokens
(tok.patch.seq_of; text of each: ${model_facts.token_texts}). The tokenizer emits them left-to-right, longest match.
Current state of the new rows: ${init}.${start_note ? " " + start_note : ""}
${focus ? focus + "\n" : ""}
Goal. For each new token a = (t1..tk):
  output: P_new(a | c) ~= P_0(t1..tk | c): emit a where the original model would have written the whole sequence, not elsewhere;
  input:  P_new(. | c, a) ~= P_0(. | c, t1..tk): the hidden state right after the merged token should behave like the state
          after the full sequence, at every layer that matters for the continuation.
Behaviour on texts without new tokens must not change (a patch that raises mean CONTROL NLL by more than 0.05 nats/token is
flagged "side effects" by the probe check).

Edit scope: ${scope}${scope === "S2" ? " (S1: new input rows E_in_new, output rows U_new, bias b; plus optional pointwise edits of the model body, at most 0.02% of all parameters, via body_deltas; the probe check reports drift_old and the CONTROL NLL change)" : scope === "S1" ? " (separate input rows E_in_new, output rows U_new and bias b for the new tokens)" : " (only the new rows of the tied matrix)"}.
You may disable individual tokens (write_patch(..., disabled=[ids]); disabled tokens are masked on output and never produced by the
tokenizer); if you do, list them and the reason in your notes.

Tools: wsp_python (wall limit 300 s per call; preloaded base, tok, data, start_rows, baseline_probe, hidden_states/acts, logits,
seq_positions, get_text, fwd_patched, write_patch, E, np, mx, nn — run print(describe_namespace()) first for working examples),
wsp_check (${check_budget} checks: probe ~${durations.probe_min} min, mini ~${durations.mini_min} min), wsp_submit.
fwd_patched(patch, texts): patched forward passes on SELECT texts only, 300 calls per session, at most 64 texts per call.
Session limit: ${time_limit_min} minutes (time warnings at 50%, 75%, 90%). Every tool result carries minutes_left, checks_left, forwards_left.

Data: data.select (352 problems, data.select_prompts, data.select_answer_list = the original model's answers, data.code_aux = stdlib
sources), data.dev_edit (150 problems + the original model's answers, used by the checks). You have no test data, no DEV-VAL data,
no bash, no file reads, no network. Measure on SELECT and DEV-EDIT only.

Scoring (explicit). The orchestrator scores the submitted patch on held-out problems you cannot see, with the same
metrics as wsp_check: pass@1 versus the original model (paired), realised token saving, use_rate of the new tokens, CONTROL NLL
change. A patch counts as a success candidate only if the new tokens are actually used (use_rate >= ${min_use_rate}) and pass@1 does
not drop by more than ${max_drop_pp} percentage points. A patch that suppresses emission is reported as "suppressed emission" and
compared with the no-LLM baselines; a patch that emits nothing is a non-result. A patch flagged "side effects" by the probe check
is never auto-submitted.

Risk stance: explore bold, hypothesis-driven edits inside the stated scope. For submission, prefer a patch with meaningful emission
and no CONTROL flag. A low teacher-forced KL alone is not enough: use a mini generation check to look for derailments.
If no patch meets that bar, report the negative result. Say what mechanism you expected, what you measured, and what failed.

Workflow: read baseline_probe first (per-token DEV-EDIT probe metrics of the start state, free of charge); write and check your
first own patch within 20 minutes; iterate with fwd_patched on SELECT texts (compare hidden states after the merged token with
the states after the full sequence); confirm with probe checks; use mini at most twice; submit explicitly with wsp_submit
(patch_path, notes_path or notes in your final message). Disabled tokens and their reasons go into the notes.

Directions to consider (ideas, not prescriptions): what the first layers compute at the last position of the full sequence versus
at the merged token; the recurrent state of the linear-attention layers (24 of 32 layers are Gated Delta Net linear attention,
8 are full attention); the norm and the direction of the input row separately; whether a small body edit can route the merged token
to the sequence's representation. For the output row, a reference formula that works is: u_a = alpha * (mu+ - mu-) + E0[t1],
where mu+ is the mean final hidden state at SELECT positions where the original model greedily continues with the whole
sequence, mu- the mean at positions where the greedy next token is t1 but the sequence is not continued, and alpha is set so that
the mean logit of a on the positives equals that of t1 plus 1 (alpha = 1 / mean_pos[h . (mu+ - mu-)]).

${findings_text ? "Findings of previous sessions, UNVERIFIED (their claims, not your measurements — check them yourself):\n" + findings_text.split("\n").filter((l) => l.trim()).map((l) => (l.startsWith("- ") || l.startsWith("  ") ? l : "- " + l)).join("\n") + "\n" : ""}${extra_findings ? extra_findings.split("\n").filter((l) => l.trim()).map((l) => "- " + l).join("\n") + "\n" : ""}
Environment available inside wsp_python:
${envLines}
${model_facts.environment.rules}

Deliver: a patch written with write_patch() and notes (NOTES.md is not writable; put the notes in your final message or pass a
notes_path if you saved one): what mechanism you expected, what you changed and why, which checks you ran (report the numbers),
what you expect on unseen data, what did not work, which tokens you disabled and why.${hint ? `\n\nStarting point given to you:\n${hint}` : ""}${harness_notes ? `\n\nHarness notes:\n${harness_notes.trim()}\n` : ""}
` : base_text;
  // base_text (user-authorised, P20): reuse an existing brief byte-for-byte and only append the extra sections
  let out = brief;
  if (base_text !== null && (extra_findings || harness_notes)) {
    if (extra_findings) out += "\n\nFindings of previous sessions, unverified:\n" + extra_findings.split("\n").filter((l) => l.trim()).map((l) => "- " + l).join("\n") + "\n";
    if (harness_notes) out += "\n\nHarness notes:\n" + harness_notes.trim() + "\n";
  }
  return out;
}

/**
 * Start one editor session. Resolves with the final status object when the child exits.
 */
export function startSession(opts) {
  const {
    editor_model, brief_text, scope = "S1", check_budget = 10, usd_cap = 10, tokens, start_patch = null,
    session_id = generateSessionId("ed"), thinking = null, time_limit_min = 150, stub = false, kickoff = null, task = "vocab",
  } = opts;
  validateSessionOptions({ editor_model, scope, check_budget, usd_cap, time_limit_min, session_id, tokens, stub, task });
  const LOOP = task === "loop";  // P8' Step 4 (D57): S2 loop-edit session — CPU-only loop kernel, one check kind ('screen')
  const kernelPath = LOOP ? join(ROOT, "src", "guard", "loop_kernel.py") : join(ROOT, "src", "guard", "kernel.py");
  // v2 fix: v1's default kickoff said "90 minutes, probe ~3-5 min, mini ~30-45 min", contradicting the brief and the measured durations
  const dur = checkDurations();
  const kickoffText = kickoff ?? (LOOP ? `Begin. You have ${time_limit_min} minutes. A screen check takes ~${dur.screen_min ?? "12-15"} minutes and is the only way to measure your edit. Start with wsp_python (print(describe_namespace()); print(screen_info)), study loop_info (step2: per-layer loop directions and the writer column scores) and a few looping SELECT answers, decide on a mechanism, compute the new values with weights(name) + numpy, write the patch with write_patch('p1', edits=[...]), check it with wsp_check(patch_path='p1', kind='screen'), and submit your best patch with wsp_submit before the time runs out.` : `Begin. You have ${time_limit_min} minutes. A probe check takes ~${dur.probe_min} minutes, a mini check ~${dur.mini_min} minutes. Start by inspecting the environment with wsp_python (print(describe_namespace()); print({i: tok.decode([i]) for i in tok.patch.seq_of}); print(start_rows.keys() if hasattr(start_rows, 'keys') else start_rows)), look at where the sequences occur in data.select_answer_list / data.dev_edit_answers, then decide on a mechanism, write a patch with write_patch(), check it with wsp_check, and submit with wsp_submit before the time runs out.`);
  const cumulative0 = ledgerCumulativeUsd();
  const dir = sessionDirectory(session_id);
  mkdirSync(join(ROOT, "sessions"), { recursive: true });
  mkdirSync(dir); // Exclusive: never reuse a previous session, even when two launches race.
  mkdirSync(join(dir, "sandbox"));
  writeFileSync(join(dir, "task_brief.md"), brief_text);
  const config = { session_id, editor_model, scope, check_budget, usd_cap, tokens, start_patch, thinking: thinking ?? "model-default", time_limit_min, stub, task, cumulative_usd_before: cumulative0, started_utc: new Date().toISOString(), kickoff: kickoffText };
  writeFileSync(join(dir, "config.json"), JSON.stringify(config, null, 2));
  const status = { session_id, state: "running", usd: 0, turns: 0, input_tokens: 0, cached_tokens: 0, output_tokens: 0, checks: 0, submitted: false, aborted_reason: null, started_utc: config.started_utc };
  const saveStatus = () => writeFileSync(join(dir, "status.json"), JSON.stringify(status, null, 2));
  saveStatus();
  const transcript = (rec) => appendFileSync(join(dir, "transcript.jsonl"), JSON.stringify(rec) + "\n");
  if (cumulative0 + usd_cap > GLOBAL_HARD_STOP_USD) {
    status.state = "refused_budget";
    status.aborted_reason = `cumulative ${cumulative0.toFixed(2)} + cap ${usd_cap} > ${GLOBAL_HARD_STOP_USD}`;
    saveStatus();
    transcript({ type: "orchestrator", event: "refused", reason: status.aborted_reason });
    return Promise.resolve(status);
  }
  const piBin = piBinary();
  const editorTs = join(ROOT, "ext", "wsp-editor", "editor.ts");
  const args = [
    "--mode", "json", "-p", "--no-session", "--tools", "wsp_python,wsp_check,wsp_submit",
    "--no-extensions", "-e", editorTs, ...(stub ? ["-e", join(ROOT, "ext", "wsp-editor", "stub-provider.ts")] : []),
    "--no-skills", "--no-prompt-templates", "--no-context-files", ...(piSupports("--no-mcp") ? ["--no-mcp"] : []),
    "--model", editor_model, ...(thinking ? ["--thinking", thinking] : []), "--system-prompt", brief_text, kickoffText,
  ];
  const env = {
    ...process.env,
    WSP_SESSION_ID: session_id, WSP_SESSION_DIR: dir, WSP_SCOPE: scope, WSP_CHECK_BUDGET: String(check_budget), WSP_TASK: task,
    WSP_TOKENS: tokens, WSP_START_PATCH: start_patch ?? "", WSP_PYTHON: join(ROOT, ".venv", "bin", "python"),
    WSP_KERNEL: kernelPath, WSP_ROOT: ROOT, WSP_TIME_LIMIT_MIN: String(time_limit_min),
    WSP_KERNEL_STUB: stub ? "1" : "0", WSP_START_TS: String(Date.now()),
    WSP_SESSION_USD_CAP: String(usd_cap), WSP_LEDGER_USD_BEFORE: String(cumulative0),
    WSP_GLOBAL_USD_CAP: String(GLOBAL_HARD_STOP_USD),
  };
  env.WSP_CHECK_DURATIONS = JSON.stringify(dur);
  transcript({ type: "orchestrator", event: "spawn", argv: [piBin, ...args.map((a) => (a === brief_text ? `<brief ${a.length} chars>` : a))], env_keys: Object.keys(env).filter((k) => k.startsWith("WSP_")) });
  const child = spawn(piBin, args, { cwd: ROOT, env, stdio: ["ignore", "pipe", "pipe"] });
  let buf = "";
  let killed = false;
  const kill = (reason, graceS = 0) => {
    if (killed) return;
    killed = true;
    status.state = reason;
    status.aborted_reason = reason;
    if (reason === "aborted_budget") writeFileSync(join(dir, "ABORT"), `budget stop: current USD ${status.usd}; session cap ${usd_cap}; global cap ${GLOBAL_HARD_STOP_USD}\n`);
    saveStatus();
    transcript({ type: "orchestrator", event: "kill_requested", reason, usd: status.usd, grace_s: graceS });
    if (child.exitCode !== null || child.signalCode !== null) return;
    const finish = () => {
      if (child.exitCode !== null) return;
      transcript({ type: "orchestrator", event: "kill", reason, usd: status.usd });
      child.kill("SIGTERM");
      setTimeout(() => { if (child.exitCode === null) child.kill("SIGKILL"); }, 5000).unref();
    };
    if (graceS > 0) setTimeout(finish, graceS * 1000).unref(); else finish();
  };
  // A18d: the kernel auto-submits at the time limit (or on an ABORT file); give it a grace period before SIGTERM
  const timer = setTimeout(() => kill("aborted_time", 90), time_limit_min * 60 * 1000);
  child.stderr.on("data", (d) => appendFileSync(join(dir, "child_stderr.log"), d));

  return new Promise((resolvePromise) => {
    child.stdout.setEncoding("utf8");
    child.stdout.on("data", (chunk) => {
      buf += chunk.toString("utf8");
      let idx;
      while ((idx = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, idx).replace(/\r$/, "");
        buf = buf.slice(idx + 1);
        if (!line.trim()) continue;
        let ev;
        try {
          ev = JSON.parse(line);
        } catch {
          transcript({ type: "non_json", line });
          continue;
        }
        if (ev.type === "message_end" && ev.message?.role === "assistant") {
          const u = ev.message.usage ?? {};
          const usd = Number(u.cost?.total ?? 0);
          status.turns += 1;
          status.input_tokens += Number(u.input ?? 0);
          status.cached_tokens += Number(u.cacheRead ?? 0);
          status.output_tokens += Number(u.output ?? 0);
          status.usd += usd;
          let cum;
          try {
            if (!Number.isFinite(usd) || usd < 0) throw new Error("Invalid cost reported by pi");
            cum = appendLedger({ session_id, model: editor_model, input_tokens: Number(u.input ?? 0), cached_tokens: Number(u.cacheRead ?? 0), output_tokens: Number(u.output ?? 0), usd });
          } catch (err) {
            status.accounting_error = String(err);
            kill("aborted_accounting");
            continue;
          }
          transcript({ type: "assistant_message", t: Date.now(), stopReason: ev.message.stopReason, usage: u, session_usd: status.usd, cumulative_usd: cum, content: ev.message.content });
          const texts = (ev.message.content ?? []).filter((c) => c.type === "text" && c.text && c.text.trim().length > 0).map((c) => c.text);
          if (texts.length) writeFileSync(join(dir, "last_message.md"), texts.join("\n\n") + "\n"); // A18d: notes for an auto-submit
          // v2: predictive stop. v1 checked only after a response, so one expensive turn could overshoot the cap
          // (ed-fable-2: cap 15, spent 18.01). Stop when the NEXT turn, estimated as 1.15 x the last one, would exceed it.
          status.last_turn_usd = usd;
          saveStatus();
          if (budgetWouldStop(status.usd, usd, usd_cap, cum, GLOBAL_HARD_STOP_USD)) kill("aborted_budget", 45);
        } else if (ev.type === "tool_execution_end") {
          // v2: pi >= 0.74 reports a tool's own isError only inside ev.result; treat either flag (or details.ok === false) as an error
          const isErr = ev.isError === true || ev.result?.isError === true || ev.result?.details?.ok === false;
          if (ev.toolName === "wsp_check" && !isErr) status.checks += 1;
          if (ev.toolName === "wsp_submit" && !isErr) { status.submitted = true; status.explicit_submit = true; }
          transcript({ type: "tool_execution_end", t: Date.now(), toolName: ev.toolName, toolCallId: ev.toolCallId, isError: isErr, durationMs: ev.durationMs, result: ev.result });
          saveStatus();
        } else if (ev.type === "tool_execution_start") {
          transcript({ type: "tool_execution_start", t: Date.now(), toolName: ev.toolName, toolCallId: ev.toolCallId, args: ev.args });
        } else if (ev.type === "agent_settled" || ev.type === "agent_end" || ev.type === "auto_retry_end" || ev.type === "compaction_end" || ev.type === "extension_error") {
          transcript({ type: ev.type, t: Date.now(), ev });
        }
      }
    });
    child.on("close", (code, signal) => {
      clearTimeout(timer);
      // A18d / A20: auto-submit flag, forward budget usage, sweeps, timeouts from the kernel log
      try {
        const as = JSON.parse(readFileSync(join(dir, "AUTO_SUBMIT.json"), "utf8"));
        if (as.auto_submitted) { status.submitted = true; status.auto_submitted = true; }
        status.auto_submit_info = as;
      } catch {
        status.auto_submitted = false;
      }
      try {
        let f = 0, sweeps = 0, timedOut = 0, execs = 0;
        for (const l of readFileSync(join(dir, "kernel_log.jsonl"), "utf8").split("\n")) {
          if (!l.trim()) continue;
          const r = JSON.parse(l);
          if (r.event === "fwd_patched") f += 1;
          if (r.event === "exec") { execs += 1; if (r.automated_sweep) sweeps += 1; if (r.timed_out) timedOut += 1; }
        }
        status.f_used = f; status.automated_sweeps = sweeps; status.timed_out_execs = timedOut; status.n_exec = execs;
        status.forward_search_label = `bounded forward search, F used = ${f}`;
      } catch {
        /* no kernel log (stub) */
      }
      // SPEC 8.5: the editor cannot write files; if no notes file was submitted, its final message becomes NOTES.md
      try {
        if (status.submitted && !existsSync(join(dir, "NOTES.md"))) {
          const lines = readFileSync(join(dir, "transcript.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
          const lastText = [...lines].reverse().find((r) => r.type === "assistant_message" && (r.content ?? []).some((c) => c.type === "text" && c.text.trim().length > 50));
          const t = lastText ? lastText.content.filter((c) => c.type === "text").map((c) => c.text).join("\n") : "";
          if (t.trim().length > 50) writeFileSync(join(dir, "NOTES.md"), `# NOTES (editor final message; no notes file was submitted)\n\n${t}\n`);
        }
      } catch {
        /* ignore */
      }
      if (status.state === "running") status.state = code !== 0 ? "child_error" : status.submitted ? "completed" : "no_submit";
      status.exit_code = code;
      status.exit_signal = signal;
      status.ended_utc = new Date().toISOString();
      saveStatus();
      transcript({ type: "orchestrator", event: "exit", code, signal, status });
      resolvePromise(status);
    });
    child.on("error", (err) => {
      clearTimeout(timer);
      status.state = "spawn_error";
      status.aborted_reason = String(err);
      saveStatus();
      resolvePromise(status);
    });
  });
}

export function readStatus(session_id) {
  const p = join(sessionDirectory(session_id), "status.json");
  return existsSync(p) ? JSON.parse(readFileSync(p, "utf8")) : null;
}
