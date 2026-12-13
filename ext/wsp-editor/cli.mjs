#!/usr/bin/env node
/**
 * Orchestrator entry point from bash (same code path as the wsp_session_start tool):
 *   node ext/wsp-editor/cli.mjs --editor-model zai/glm-5.4 --tokens <tokens.json> --init mean --scope S1 --check-budget 10 --usd-cap 10
 *        [--stub] [--start-patch <dir>] [--hint <text|@file>] [--session <id>] [--time-limit-min 150] [--thinking high]
 *        [--findings @file|none] [--focus @file|none] [--start-note <text>] [--extra-findings @file] [--harness-notes @file]
 *        [--min-use-rate 0.30] [--max-drop-pp 2] [--brief-file @file (reuse an earlier brief verbatim)] [--kickoff <text|@file>]
 *        [--task loop --scope S2]   P8' Step 4 (D57): S2 loop-edit session on the CPU-only loop kernel (src/guard/loop_kernel.py); brief via --brief-file
 * Prints the final status JSON. Facts for the brief are produced by src/model/brief_facts.py (verified values only).
 */
import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { checkDurations, formatTaskBrief, generateSessionId, sessionDirectory, startSession, validateSessionOptions, ROOT } from "./session.mjs";

function parseArgv(argv) {
  const out = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith("--")) {
      const k = a.slice(2);
      const v = argv[i + 1] && !argv[i + 1].startsWith("--") ? argv[++i] : "true";
      out[k] = v;
    }
  }
  return out;
}

async function main() {
  const a = parseArgv(process.argv.slice(2));
  const session_id = a.session ?? generateSessionId("ed");
  const options = {
    editor_model: a["editor-model"], scope: a.scope ?? "S1", check_budget: Number(a["check-budget"] ?? 10),
    usd_cap: Number(a["usd-cap"] ?? 10), tokens: a.tokens, start_patch: a["start-patch"] ?? null,
    session_id, thinking: a.thinking ?? null, time_limit_min: Number(a["time-limit-min"] ?? 150),
    stub: a.stub === "true", kickoff: a.kickoff ? (a.kickoff.startsWith("@") ? readFileSync(a.kickoff.slice(1), "utf8") : a.kickoff) : null, task: a.task ?? "vocab",
  };
  validateSessionOptions(options);
  const dir = sessionDirectory(session_id);
  const hint = a.hint ? (a.hint.startsWith("@") ? readFileSync(a.hint.slice(1), "utf8") : a.hint) : null;
  const durations = checkDurations();
  const extra_findings = a["extra-findings"] ? (a["extra-findings"].startsWith("@") ? readFileSync(a["extra-findings"].slice(1), "utf8") : a["extra-findings"]) : null;
  const harness_notes = a["harness-notes"] ? (a["harness-notes"].startsWith("@") ? readFileSync(a["harness-notes"].slice(1), "utf8") : a["harness-notes"]) : null;
  const readArg = (v) => (v && v !== "none" ? (v.startsWith("@") ? readFileSync(v.slice(1), "utf8") : v) : null);
  // v2: v1's hard-coded findings / failure description / start-state claim are now inputs (defaults = the v1 texts)
  const findings_text = readArg(a.findings ?? `@${join(ROOT, "ext", "wsp-editor", "briefs", "findings_v1.md")}`);
  const focus = readArg(a.focus ?? `@${join(ROOT, "ext", "wsp-editor", "briefs", "focus_input_role.md")}`);
  const start_note = readArg(a["start-note"] ?? null);
  const base_text = a["brief-file"] ? readFileSync(a["brief-file"].replace(/^@/, ""), "utf8") : null;  // exact reuse of an earlier session's brief
  const facts = base_text === null ? JSON.parse(execFileSync(join(ROOT, ".venv", "bin", "python"), ["src/model/brief_facts.py", a.tokens, a.init ?? "mean"], { cwd: ROOT, encoding: "utf8" })) : null;
  const brief_text = formatTaskBrief({ ...options, model_facts: facts, n_tokens: facts?.m, init: a.init ?? "mean", hint, durations, extra_findings, harness_notes, base_text, findings_text, focus, start_note,
    min_use_rate: Number(a["min-use-rate"] ?? 0.30), max_drop_pp: Number(a["max-drop-pp"] ?? 2) });
  const status = await startSession({ ...options, brief_text });
  writeFileSync(join(dir, "final_status.json"), JSON.stringify(status, null, 2));
  console.log(JSON.stringify(status));
  process.exitCode = status.state === "completed" ? 0 : 2;
}
main().catch((e) => { console.error(e); process.exit(1); });
