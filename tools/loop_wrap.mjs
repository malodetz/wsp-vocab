// P8' Step 4: print the sandboxed kernel command of a loop-edit session (the same wrapKernel call as ext/wsp-editor/editor.ts).
//   node tools/loop_wrap.mjs <session dir> <session id> [check budget] [time limit min]
import { wrapKernel } from "../ext/wsp-editor/sandbox.mjs";
const [sessionDir, session, budget = "2", limit = "30"] = process.argv.slice(2);
const root = new URL("..", import.meta.url).pathname.replace(/\/$/, "");
console.log(JSON.stringify(wrapKernel({ py: `${root}/.venv/bin/python`, args: [`${root}/src/guard/loop_kernel.py`, "--session", session, "--check-budget", budget, "--time-limit-min", limit], sessionDir, root, stub: false })));
