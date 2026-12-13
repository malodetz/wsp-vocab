/**
 * Self-test only (SPEC §8.1.7): registers provider "wsp-stub" pointing at the local scripted mock server
 * (ext/wsp-editor/mock-server.mjs). Loaded into the editor child together with editor.ts when stub=true.
 * Prices are per token in USD (same shape as real models) so that pi computes usage.cost.total.
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

export default function (pi: ExtensionAPI) {
  const port = process.env.WSP_MOCK_PORT;
  if (!port) throw new Error("WSP_MOCK_PORT not set");
  const scenarios = ["full-cycle", "budget-exhaust", "money", "loop-cycle"];
  pi.registerProvider("wsp-stub", {
    name: "WSP stub (self-test)",
    baseUrl: `http://127.0.0.1:${port}/v1`,
    apiKey: "stub",
    api: "openai-completions",
    models: scenarios.map((s) => ({
      id: s,
      name: `stub ${s}`,
      reasoning: false,
      input: ["text"],
      cost: { input: 1e-6, output: 5e-5, cacheRead: 1e-7, cacheWrite: 1e-6 },
      contextWindow: 128000,
      maxTokens: 4096,
    })),
  });
}
