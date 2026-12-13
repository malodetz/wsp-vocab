#!/usr/bin/env node
/**
 * Extension self-test (SPEC §8.1.7): a dummy session with a stub model completes the full cycle and aborts
 * correctly on the check budget and on money. Uses the scripted mock provider (no real model, no cost) and the
 * stub kernel (no Python). Runtime outputs go to runs/e5_selftest/latest/, never to the real LEDGER.csv.
 *   node ext/wsp-editor/selftest.mjs
 */
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import assert from "node:assert/strict";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { startMockServer } from "./mock-server.mjs";

// set the env BEFORE importing session.mjs (ESM imports are hoisted, so use a dynamic import)
const ROOT = process.env.WSP_ROOT ?? fileURLToPath(new URL("../..", import.meta.url));
const OUT = join(ROOT, "runs", "e5_selftest", "latest");
mkdirSync(OUT, { recursive: true });
const ledgerPath = join(OUT, "LEDGER_selftest.csv");
if (existsSync(ledgerPath)) rmSync(ledgerPath);
process.env.WSP_LEDGER = ledgerPath;
process.env.WSP_ROOT = ROOT;
const { startSession } = await import("./session.mjs");

const failures = [];
const check = (cond, msg) => { if (!cond) failures.push(msg); console.log(`${cond ? "ok  " : "FAIL"} ${msg}`); };

const brief = (B) => `You are editing the weights of a language model directly. (self-test brief, B=${B})\nTools: wsp_python, wsp_check (${B} checks left), wsp_submit.`;

async function run(name, { scenario, B, cap }) {
  const session_id = `selftest_${name}_${Date.now()}`;
  const status = await startSession({ editor_model: `wsp-stub/${scenario}`, brief_text: brief(B), scope: "S1", check_budget: B, usd_cap: cap, tokens: "selftest", session_id, stub: true, time_limit_min: 10, kickoff: "Self-test kickoff." });
  console.log(`   -> ${name}: ${JSON.stringify(status)}`);
  return { session_id, status };
}

async function main() {
  const { server, port, requests } = await startMockServer({ logPath: join(OUT, "mock_requests.jsonl") });
  process.env.WSP_MOCK_PORT = String(port);
  try {
    const a = await run("full_cycle", { scenario: "full-cycle", B: 10, cap: 10 });
    check(a.status.state === "completed", "full cycle: state completed");
    check(a.status.submitted === true, "full cycle: wsp_submit accepted");
    check(a.status.checks === 1, "full cycle: exactly 1 successful check counted");
    check(a.status.turns === 4, "full cycle: 4 model responses (python, check, submit, final text)");
    check(a.status.usd > 0 && a.status.usd < 0.1, "full cycle: usd recorded and small");
    const t = readFileSync(join(ROOT, "sessions", a.session_id, "transcript.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
    check(t.some((r) => r.type === "tool_execution_end" && r.toolName === "wsp_python" && r.isError === false), "full cycle: wsp_python executed");
    check(t.some((r) => r.type === "tool_execution_end" && r.toolName === "wsp_check" && r.isError === false), "full cycle: wsp_check executed");
    check(t.every((r) => !(r.type === "tool_execution_start" && !["wsp_python", "wsp_check", "wsp_submit"].includes(r.toolName))), "full cycle: no other tool was called");
    check(t.filter((r) => r.type === "assistant_message").length === 4, "full cycle: 4 assistant messages in transcript");
    const duplicate = { session_id: a.session_id, editor_model: "wsp-stub/full-cycle", brief_text: "must not overwrite", stub: true };
    assert.throws(() => startSession(duplicate), /EEXIST/);
    check(readFileSync(join(ROOT, "sessions", a.session_id, "task_brief.md"), "utf8") === brief(10), "duplicate ID: original brief unchanged");
    assert.throws(() => startSession({ ...duplicate, usd_cap: NaN }), /nonnegative finite/);
    assert.throws(() => startSession({ ...duplicate, session_id: "../old" }), /Invalid session ID/);

    const b = await run("budget", { scenario: "budget-exhaust", B: 2, cap: 10 });
    check(b.status.state === "completed" && b.status.submitted, "budget: session completed and submitted after exhaustion");
    check(b.status.checks === 2, "budget: exactly B=2 checks were charged");
    const tb = readFileSync(join(ROOT, "sessions", b.session_id, "transcript.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
    const refused = tb.filter((r) => r.type === "tool_execution_end" && r.toolName === "wsp_check" && r.isError === true && /budget exhausted/.test(JSON.stringify(r.result)));
    check(refused.length >= 1, `budget: ${refused.length} check(s) refused with 'budget exhausted'`);

    const c = await run("money", { scenario: "money", B: 10, cap: 0.08 });
    check(c.status.state === "aborted_budget", "money: session aborted on projected spend");
    check(c.status.usd > 0 && c.status.usd < 0.08, "money: stop happened before crossing the cap");
    check(requests.filter((r) => r.scenario === "money").length === 1, "money: no second request during the grace period");
    check(Number(readFileSync(ledgerPath, "utf8").split("\n")[1].split(",")[6]) > 0, "ledger: sub-microdollar spend retained");

    // P8' Step 4 (D57): the loop task on the stub kernel — same cycle, check kind 'screen', scope S2, no --tokens
    const lp = await startSession({ editor_model: "wsp-stub/loop-cycle", brief_text: "Loop-edit self-test brief.", scope: "S2", task: "loop", check_budget: 1, usd_cap: 10, session_id: `selftest_loop_${Date.now()}`, stub: true, time_limit_min: 10 });
    console.log(`   -> loop: ${JSON.stringify(lp)}`);
    check(lp.state === "completed" && lp.submitted, "loop: session completed and submitted");
    check(lp.checks === 1, "loop: exactly 1 screen check charged");
    const tl = readFileSync(join(ROOT, "sessions", lp.session_id, "transcript.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
    check(tl.some((r) => r.type === "tool_execution_end" && r.toolName === "wsp_check" && r.isError === false && JSON.stringify(r.result).includes('"kind":"screen"')), "loop: wsp_check(kind='screen') scored by eval_screen");
    const lcfg = JSON.parse(readFileSync(join(ROOT, "sessions", lp.session_id, "config.json"), "utf8"));
    check(lcfg.task === "loop" && lcfg.scope === "S2" && tl.some((r) => r.type === "orchestrator" && r.event === "spawn" && r.env_keys.includes("WSP_TASK")), "loop: session config task=loop, scope S2, WSP_TASK passed to the editor child (kernel = src/guard/loop_kernel.py, see tests/test_loop_kernel.py)");
    assert.throws(() => startSession({ editor_model: "wsp-stub/loop-cycle", brief_text: "x", scope: "S1", task: "loop", check_budget: 1, usd_cap: 1, session_id: "selftest_loop_bad", stub: true }), /S2/);
    check(true, "loop: scope S1 refused for the loop task");

    const ledger = readFileSync(ledgerPath, "utf8").trim().split("\n");
    check(ledger[0] === "timestamp,session_id,model,input_tokens,cached_tokens,output_tokens,usd,cumulative_usd", "ledger: header intact");
    check(ledger.length - 1 === a.status.turns + b.status.turns + c.status.turns + lp.turns, "ledger: one row per model response");
    check(requests.length > 0 && requests.every((r) => JSON.stringify(r.tools) === JSON.stringify(["wsp_check", "wsp_python", "wsp_submit"])), "mock: every request exposed exactly the three wsp_* tools");
    const req = requests.find((r) => r.scenario === "full-cycle");
    check(req && req.callsSoFar.length >= 0, "mock: requests logged");
    // the real ledger must be untouched
    const real = readFileSync(join(ROOT, "LEDGER.csv"), "utf8").trim().split("\n");
    check(real.every((l) => !l.includes("selftest_")), "real LEDGER.csv untouched by the self-test");
    rmSync(join(ROOT, "sessions", "selftest_loop_bad"), { recursive: true, force: true });

    const report = { passed: failures.length === 0, failures, sessions: { full_cycle: a, budget: b, money: c, loop: lp }, n_mock_requests: requests.length, ledger_rows: ledger.length - 1 };
    writeFileSync(join(OUT, "report.json"), JSON.stringify(report, null, 2));
    console.log(failures.length === 0 ? "SELFTEST PASSED" : `SELFTEST FAILED: ${failures.length}`);
    process.exitCode = failures.length === 0 ? 0 : 1;
  } finally {
    server.close();
  }
}
main().catch((e) => { console.error(e); process.exit(1); });
