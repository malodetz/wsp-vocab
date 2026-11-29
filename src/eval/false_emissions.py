"""Classify merged-token emissions of DEV-VAL-fast runs against M0's text (correct / spurious / after divergence).
   python src/eval/false_emissions.py --arms statv2_dev_val statv2safe_dev_val ed-glm-2_dev_val --out runs/false_emissions.json"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from tokenizers import Tokenizer
from src.tok.patch import TokenPatch
from src.eval.emissions import spans_from_text, spans_from_gen_ids, first_divergence, classify, summarize

WINDOW = 30

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arms", nargs="+", default=["statv2_dev_val", "statv2safe_dev_val", "ed-glm-2_dev_val"]); ap.add_argument("--out", default="runs/false_emissions.json")
    a = ap.parse_args()
    hf = Tokenizer.from_file(str(ROOT / "models/qwen35-4b-bf16/tokenizer.json"))
    m0 = {json.loads(l)["question_id"]: json.loads(l) for l in (ROOT / "runs/m0_dev_val/outputs.jsonl").read_text().splitlines() if l.strip()}
    m0_pass = {r["question_id"]: bool(r["graded_list"][0]) for r in json.loads((ROOT / "runs/m0_dev_val/custom_outputs_codegeneration_output_eval_all.json").read_text())}
    out = {}
    for run in a.arms:
        rd = ROOT / "runs" / run
        cfg = json.loads((rd / "config.json").read_text())
        patch = TokenPatch.load(ROOT / cfg["engine"].split(":", 1)[1] / "tokens.json")
        toktext = {nid: hf.decode(patch.expand([nid]), skip_special_tokens=False) for nid in patch.seq_of}
        arm = {json.loads(l)["question_id"]: json.loads(l) for l in (rd / "outputs.jsonl").read_text().splitlines() if l.strip()}
        arm_pass = {r["question_id"]: bool(r["graded_list"][0]) for r in json.loads((rd / "custom_outputs_codegeneration_output_eval_all.json").read_text())}
        exact = all(isinstance(r.get("gen_ids"), list) for r in arm.values())
        per_answer, harm = {"a": 0, "b": 0, "window_broken": 0, "a_answers": set(), "b_answers": set()}, {"a": 0, "b": 0}
        per_answer = []
        harm = {"a": 0, "b": 0, "a_answers": set(), "b_answers": set()}
        for q, r in arm.items():
            if exact:
                spans, em = spans_from_gen_ids(r["gen_ids"], patch, hf)
            else:
                spans, em = spans_from_text(r["text"], hf, patch)
            broken = (not arm_pass.get(q)) and m0_pass.get(q, False)
            d = first_divergence(r["text"], m0[q]["text"]) if q in m0 else len(r["text"])
            em = classify(em, m0[q]["text"] if q in m0 else "", d)
            i_d = next((i for i, (s0, s1) in enumerate(spans) if s1 > d), len(spans))
            if broken:
                for e in em:
                    if e["cls"] in ("correct", "spurious") and i_d - WINDOW <= e["tok_index"] <= i_d:
                        harm["a" if e["cls"] == "correct" else "b"] += 1
                        harm["a_answers" if e["cls"] == "correct" else "b_answers"].add(q)
            per_answer.append({"broken": broken, "passes": bool(arm_pass.get(q)), "emissions": em})
        per, tot = summarize(per_answer, patch, toktext)
        n_broken = sum(1 for x in per_answer if x["broken"])
        res = {"positions": "exact (gen_ids)" if exact else "reconstructed from text (approximate)", "n_answers": len(arm), "n_broken": n_broken,
               "attributed_harm_window30": {"a_correct_input_role": harm["a"], "b_spurious_output_role": harm["b"], "a_answers": len(harm["a_answers"]), "b_answers": len(harm["b_answers"]),
                                             "share_b": harm["b"] / (harm["a"] + harm["b"]) if (harm["a"] + harm["b"]) else None},
               "overall": tot, "per_token": {str(k): v for k, v in sorted(per.items(), key=lambda kv: -(kv[1]["correct"] + kv[1]["spurious"]))}}
        out[run] = res
        print(f"\n=== {run} [{res['positions']}] answers {len(arm)}, broken {n_broken}; emissions {tot['emissions']}: correct {tot['correct']}, spurious {tot['spurious']}, after-divergence {tot['after']}; free-running false-emission rate {tot['false_emission_rate']:.3f}; answers with >=1 spurious emission: {tot['answers_with_spurious']}")
        print(f"attributed harm (window 30 before divergence, broken answers): (a) correct emission -> input role: {harm['a']} emissions in {len(harm['a_answers'])} answers; (b) spurious -> output role: {harm['b']} emissions in {len(harm['b_answers'])} answers; share (b) = {res['attributed_harm_window30']['share_b']}")
        print(f"{'token':22s} {'emis':>5s} {'corr':>5s} {'spur':>5s} {'after':>5s} {'FER':>6s} | broken: corr spur | passing: corr spur")
        for p in per.values():
            print(f"{p['text']!r:22s} {p['emissions']:5d} {p['correct']:5d} {p['spurious']:5d} {p['after']:5d} {('%.3f' % p['false_emission_rate']) if p['false_emission_rate'] is not None else '   -':>6s} | {p['correct_broken']:8d} {p['spurious_broken']:4d} | {p['correct_passing']:8d} {p['spurious_passing']:4d}")
    (ROOT / a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))

if __name__ == "__main__":
    main()
