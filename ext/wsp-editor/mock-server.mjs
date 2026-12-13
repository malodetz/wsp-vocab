/**
 * Scripted OpenAI-compatible mock for the extension self-test (SPEC §8.1.7). No real model, no cost.
 * The scenario is the model id:  wsp-stub/<scenario>
 *   full-cycle    : wsp_python -> wsp_check(probe) -> wsp_submit -> final text
 *   budget-exhaust: wsp_check repeated (budget + 3 times) -> wsp_submit -> final text
 *   money         : like full-cycle but reports a huge output token count (cost > any sane cap)
 *   loop-cycle    : P8' Step 4 (D57): wsp_python -> wsp_check(screen) -> wsp_submit -> final text
 * Every request is logged (tool names, message roles) so the self-test can assert that the editor saw
 * exactly the three wsp_* tools and nothing else.
 */
import { createServer } from "node:http";
import { appendFileSync } from "node:fs";

export function startMockServer({ port = 0, logPath = null } = {}) {
  const requests = [];
  const server = createServer((req, res) => {
    let body = "";
    req.on("data", (c) => (body += c));
    req.on("end", () => {
      if (!req.url?.includes("/chat/completions")) {
        res.writeHead(404).end();
        return;
      }
      const payload = JSON.parse(body);
      const scenario = String(payload.model).split("/").pop();
      const messages = payload.messages ?? [];
      const toolMsgs = messages.filter((m) => m.role === "tool");
      const callsSoFar = messages.flatMap((m) => (m.role === "assistant" && Array.isArray(m.tool_calls) ? m.tool_calls.map((t) => t.function.name) : []));
      const tools = (payload.tools ?? []).map((t) => t.function.name).sort();
      requests.push({ scenario, n_messages: messages.length, tools, callsSoFar: [...callsSoFar] });
      if (logPath) appendFileSync(logPath, JSON.stringify({ t: Date.now(), scenario, tools, callsSoFar, n_messages: messages.length, system_prefix: String(messages[0]?.content ?? "").slice(0, 80) }) + "\n");

      let call = null;
      let text = null;
      const nChecks = callsSoFar.filter((n) => n === "wsp_check").length;
      const submitted = callsSoFar.includes("wsp_submit");
      if (submitted) {
        text = "Submitted. Stopping.";
      } else if (scenario === "loop-cycle") {
        if (callsSoFar.length === 0) call = ["wsp_python", { code: "import numpy as np\nW = weights('model.layers.17.feed_forward.w2.weight')\nprint('stub loop editor', W.shape, np.arange(3).sum())" }];
        else if (nChecks === 0) call = ["wsp_check", { patch_path: "p1", kind: "screen" }];
        else call = ["wsp_submit", { patch_path: "p1" }];
      } else if (scenario === "full-cycle" || scenario === "money") {
        if (callsSoFar.length === 0) call = ["wsp_python", { code: "import numpy as np\nprint('stub editor', np.arange(3).sum())" }];
        else if (nChecks === 0) call = ["wsp_check", { patch_path: "p1", kind: "probe" }];
        else call = ["wsp_submit", { patch_path: "p1", notes_path: "NOTES.md" }];
      } else if (scenario === "budget-exhaust") {
        if (nChecks < 6) call = ["wsp_check", { patch_path: "p1", kind: "probe" }];
        else call = ["wsp_submit", { patch_path: "p1" }];
      } else {
        res.writeHead(400, { "content-type": "application/json" }).end(JSON.stringify({ error: { message: `unknown scenario ${scenario}` } }));
        return;
      }
      const id = `chatcmpl-stub-${requests.length}`;
      const usage = scenario === "money"
        ? { prompt_tokens: 50000, completion_tokens: 1000000000, total_tokens: 1000050000, prompt_tokens_details: { cached_tokens: 0 } } // 1e9 output tokens x 5e-5 USD/M = 50,000 USD
        : { prompt_tokens: 1200, completion_tokens: 40, total_tokens: 1240, prompt_tokens_details: { cached_tokens: 800 } };
      const base = { id, object: "chat.completion.chunk", created: Date.now(), model: payload.model };
      const chunks = [];
      if (call) {
        chunks.push({ ...base, choices: [{ index: 0, delta: { role: "assistant", tool_calls: [{ index: 0, id: `call_${requests.length}_${call[0]}`, type: "function", function: { name: call[0], arguments: "" } }] }, finish_reason: null }] });
        chunks.push({ ...base, choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { arguments: JSON.stringify(call[1]) } }] }, finish_reason: null }] });
        chunks.push({ ...base, choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }] });
      } else {
        chunks.push({ ...base, choices: [{ index: 0, delta: { role: "assistant", content: text }, finish_reason: null }] });
        chunks.push({ ...base, choices: [{ index: 0, delta: {}, finish_reason: "stop" }] });
      }
      chunks.push({ ...base, choices: [], usage });
      if (payload.stream) {
        res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
        for (const c of chunks) res.write(`data: ${JSON.stringify(c)}\n\n`);
        res.write("data: [DONE]\n\n");
        res.end();
      } else {
        const last = chunks[chunks.length - 2];
        const message = call
          ? { role: "assistant", content: null, tool_calls: [{ id: `call_${requests.length}_${call[0]}`, type: "function", function: { name: call[0], arguments: JSON.stringify(call[1]) } }] }
          : { role: "assistant", content: text };
        res.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify({ ...base, object: "chat.completion", choices: [{ index: 0, message, finish_reason: call ? "tool_calls" : "stop" }], usage }));
      }
    });
  });
  return new Promise((resolve) => server.listen(port, "127.0.0.1", () => resolve({ server, port: server.address().port, requests })));
}
