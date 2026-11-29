"""Synthetic-file test for tools/saving_potential.py (no mlx, no model). Run: python tools/test_saving_potential.py  (or pytest -q tools)"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "saving_potential.py"


def make_logs(path: Path, n: int = 60):
    secret_sentence = "ThisIsTheRawLogTextThatMustNeverAppearInTheOutput123"
    snippet_in = "import heapq\n\ndef solve():\n    heap = []\n    heapq.heappush(heap, (0, 1))\n    return heap\n"
    snippet_out = "```python\nimport sys\n\ndef main():\n    n = int(input())\n    print(n * 2)\n\nmain()\n```\n"
    with path.open("w") as f:
        for i in range(n):
            rec = {
                "timestamp": f"2026-01-{1 + i // 28:02d}-{1 + i % 28:02d}T{i % 24:02d}:00:00Z",
                "request": {"model": "x", "messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": f"Question {i}: {secret_sentence}\n\n" + snippet_in * (1 + i % 3)}]},
                "response": {"choices": [{"message": {"role": "assistant", "content": f"Answer {i}. " + snippet_out * (1 + i % 2)}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}},
            }
            f.write(json.dumps(rec) + "\n")
        f.write("{not json\n")  # malformed line
        f.write("\n")
    return secret_sentence


def run(test_dir: Path):
    logs = test_dir / "chats.jsonl"
    secret = make_logs(logs)
    tok = str(ROOT / "models" / "qwen35-4b-bf16") if (ROOT / "models" / "qwen35-4b-bf16" / "tokenizer.json").exists() else "gpt2"
    out_ns = test_dir / "potential_nostrings.json"
    r = subprocess.run([sys.executable, str(TOOL), "--logs", str(logs), "--tokenizer", tok, "--out", str(out_ns), "--no-strings", "--quiet", "--max-m", "64", "--min-df", "2"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads(out_ns.read_text())
    assert d["rows"]["total"] == 60 and d["rows"]["bad_lines"] == 1, d["rows"]
    assert d["rows"]["select"] == 48 and d["rows"]["heldout"] == 12, d["rows"]
    assert d["params"]["no_strings"] is True
    assert d["n_candidates_picked"] > 0
    assert all("text" not in c for c in d["top_candidates"]), "--no-strings must omit candidate text"
    assert secret not in out_ns.read_text(), "raw log text leaked into the output"
    assert d["tokens"]["heldout_input"] > 0 and d["tokens"]["heldout_output"] > 0
    for m, v in d["heldout_saving"].items():
        assert 0.0 <= v["output"]["saving"] < 1.0 and 0.0 <= v["input"]["saving"] < 1.0
    # with strings (default): candidates carry their decoded text; still no raw log text
    out_s = test_dir / "potential.json"
    r2 = subprocess.run([sys.executable, str(TOOL), "--logs", str(logs), "--tokenizer", tok, "--out", str(out_s), "--quiet", "--max-m", "64", "--min-df", "2"], capture_output=True, text=True)
    assert r2.returncode == 0, r2.stderr[-2000:]
    d2 = json.loads(out_s.read_text())
    assert d2["top_candidates"] and all("text" in c for c in d2["top_candidates"])
    assert secret not in out_s.read_text()
    # the repeated output snippet must produce a measurable held-out output saving
    mmax = max(d2["heldout_saving"], key=lambda k: int(k.split("=")[1]))
    assert d2["heldout_saving"][mmax]["output"]["saving"] > 0.02, d2["heldout_saving"]
    assert all(int(k.split("=")[1]) in (32, 128, 512, 2048, d2["n_candidates_picked"]) for k in d2["heldout_saving"])
    print("test_saving_potential OK:", "picks", d2["n_candidates_picked"], "| held-out saving at", mmax, {side: round(v["saving"], 4) for side, v in d2["heldout_saving"][mmax].items()})


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        run(Path(td))
