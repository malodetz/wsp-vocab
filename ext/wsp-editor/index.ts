/**
 * wsp-editor — orchestrator-side pi extension (SPEC §8.1.1). Registers wsp_session_start and wsp_session_status.
 * Load with `pi -e ext/wsp-editor/index.ts` (or place/symlink this directory under .pi/extensions/).
 * wsp_session_start runs in the background and returns session_id immediately; poll with wsp_session_status.
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { generateSessionId, ROOT, startSession, writeTaskBrief } from "./session.mjs";

export default function (pi: ExtensionAPI) {
  const running = new Map<string, Promise<any>>();

  pi.registerTool({
    name: "wsp_session_start",
    label: "wsp_session_start",
    description: "Start an isolated editor session (separate pi process with only wsp_python/wsp_check/wsp_submit). Returns session_id; poll with wsp_session_status.",
    parameters: Type.Object({
      editor_model: Type.String({ description: "pi model id, e.g. zai/glm-5.4 or openrouter/openai/gpt-6-astra" }),
      task_brief_path: Type.Optional(Type.String({ description: "path to a task brief; if omitted, generated from tokens/init/scope" })),
      scope: Type.Union([Type.Literal("S0"), Type.Literal("S1"), Type.Literal("S2")]),
      check_budget: Type.Number({ description: "B in {10, 25, 50}" }),
      usd_cap: Type.Number({ description: "max USD per session (10)" }),
      tokens: Type.Optional(Type.String({ description: "tokens.json of the session's token set (required if task_brief_path omitted)" })),
      init: Type.Optional(Type.String({ description: "starting state label for the brief (mean, stat, ...)" })),
      start_patch: Type.Optional(Type.String({ description: "patch directory to preload as the starting rows" })),
      stub: Type.Optional(Type.Boolean({ description: "self-test: stub kernel, no Python" })),
      time_limit_min: Type.Optional(Type.Number({ description: "session time limit in minutes (A18e): GLM sessions 120, paid sessions 150" })),
    }),
    async execute(_id, p) {
      const session_id = generateSessionId("ed");
      const dir = join(ROOT, "sessions", session_id);
      let brief_text: string;
      if (p.task_brief_path) {
        brief_text = readFileSync(p.task_brief_path, "utf8");
      } else {
        if (!p.tokens) throw new Error("tokens is required when task_brief_path is omitted");
        const facts = JSON.parse(execFileSync(join(ROOT, ".venv", "bin", "python"), ["src/model/brief_facts.py", p.tokens, p.init ?? "mean"], { cwd: ROOT, encoding: "utf8" }));
        brief_text = readFileSync(writeTaskBrief(dir, { model_facts: facts, n_tokens: facts.m, init: p.init ?? "mean", scope: p.scope, check_budget: p.check_budget, hint: null }), "utf8");
      }
      const promise = startSession({
        editor_model: p.editor_model, brief_text, scope: p.scope, check_budget: p.check_budget, usd_cap: p.usd_cap,
        tokens: p.tokens ?? "", start_patch: p.start_patch ?? null, session_id, stub: p.stub ?? false, time_limit_min: p.time_limit_min ?? 150,
      });
      running.set(session_id, promise);
      promise.finally(() => running.delete(session_id));
      return { content: [{ type: "text", text: JSON.stringify({ session_id, dir }) }], details: { session_id, dir } };
    },
  });

  pi.registerTool({
    name: "wsp_session_status",
    label: "wsp_session_status",
    description: "Status of an editor session started with wsp_session_start (state, usd, turns, checks, submitted).",
    parameters: Type.Object({ session_id: Type.String() }),
    async execute(_id, p) {
      const path = join(ROOT, "sessions", p.session_id, "status.json");
      let status: any = null;
      try {
        status = JSON.parse(readFileSync(path, "utf8"));
      } catch {
        status = { error: "no such session" };
      }
      return { content: [{ type: "text", text: JSON.stringify(status) }], details: status };
    },
  });
}
