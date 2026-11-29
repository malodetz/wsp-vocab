"""Attribution of harm (user request, 2026-11-29): for each broken problem (arm fails, M0 passes) on DEV-VAL-fast, find the
first position where the arm's text diverges from M0's and which merged tokens were emitted within the 30 tokens before it.
Emission positions are reconstructed by applying the session's patched tokenizer to the arm's own text (greedy longest match,
which is what the model's emission of a merged token reproduces); the reconstruction is calibrated against the recorded
per-answer emission counts.   python src/eval/attribution.py --arms statv2_dev_val ed-glm-2_dev_val --out runs/attribution.json
"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tokenizers import Tokenizer
from src.tok.patch import TokenPatch

WINDOW = 30


def emissions_with_spans(text, hf, patch):
    enc = hf.encode(text, add_special_tokens=False)
    ids, offs = list(enc.ids), enc.offsets
    out, i, n, L = [], 0, len(ids), patch._maxlen
    tok_index = 0
    while i < n:
        hit = None
        for k in range(min(L, n - i), 1, -1):
            nid = patch.id_of.get(tuple(ids[i:i + k]))
            if nid is not None and nid not in patch.disabled:
                hit = (nid, k); break
        if hit:
            out.append({"tok_index": tok_index, "new_id": hit[0], "start": offs[i][0], "end": offs[i + hit[1] - 1][1]})
            i += hit[1]
        else:
            i += 1
        tok_index += 1
    return out, tok_index


def first_divergence(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arms", nargs="+", default=["statv2_dev_val", "ed-glm-2_dev_val"]); ap.add_argument("--out", default="runs/attribution.json")
    a = ap.parse_args()
    hf = Tokenizer.from_file(str(ROOT / "models/qwen35-4b-bf16/tokenizer.json"))
    m0 = {json.loads(l)["question_id"]: json.loads(l) for l in (ROOT / "runs/m0_dev_val/outputs.jsonl").read_text().splitlines() if l.strip()}
    m0_pass = {r["question_id"]: bool(r["graded_list"][0]) for r in json.loads((ROOT / "runs/m0_dev_val/custom_outputs_codegeneration_output_eval_all.json").read_text())}
    result = {}
    for run in a.arms:
        rd = ROOT / "runs" / run
        cfg = json.loads((rd / "config.json").read_text())
        patch = TokenPatch.load(ROOT / cfg["engine"].split(":", 1)[1] / "tokens.json")
        toktext = {nid: "".join(hf.decode([t], skip_special_tokens=False) for t in seq) for nid, seq in patch.seq_of.items()}
        arm = {json.loads(l)["question_id"]: json.loads(l) for l in (rd / "outputs.jsonl").read_text().splitlines() if l.strip()}
        arm_pass = {r["question_id"]: bool(r["graded_list"][0]) for r in json.loads((rd / "custom_outputs_codegeneration_output_eval_all.json").read_text())}
        per = {nid: {"text": toktext[nid], "emissions": 0, "reconstructed": 0, "broken_answers_attributed": 0, "broken_answers_unique": 0, "emissions_followed_by_divergence": 0, "emissions_in_broken_answers": 0, "dist_tokens": []} for nid in sorted(patch.seq_of)}
        broken = [q for q in arm if not arm_pass.get(q) and m0_pass.get(q)]
        exact = all(isinstance(r.get("gen_ids"), list) for r in arm.values())
        recon_total = recorded_total = 0
        per_problem = []
        for q, r in arm.items():
            if exact:  # exact emission positions from the recorded generated IDs (token index == generation step)
                gen = r["gen_ids"]; em = []; old_len = 0
                for step, t in enumerate(gen):
                    if t in patch.seq_of and t not in patch.disabled:
                        em.append({"tok_index": step, "new_id": t, "start": None, "end": None})
                stream_len = len(gen)
                # divergence char -> token index via decoding prefixes is not available; use step == token index and map the
                # divergence position by decoding the generated stream progressively (old-token char offsets)
                enc = hf.decode(patch.expand(gen))
                pos = 0
                spans = []
                for step, t in enumerate(gen):
                    piece = hf.decode(patch.expand([t]), skip_special_tokens=False)
                    spans.append((pos, pos + len(piece))); pos += len(piece)
                for e in em:
                    e["start"], e["end"] = spans[e["tok_index"]]
            else:
                em, stream_len = emissions_with_spans(r["text"], hf, patch)
            recon_total += len(em); recorded_total += r.get("n_new_ids_emitted", 0) or 0
            d = first_divergence(r["text"], m0[q]["text"]) if q in m0 else None
            is_broken = q in broken
            # token index of the divergence
            i_d = (next((i for i, (s0, s1) in enumerate(spans) if s1 > d), stream_len) if exact else next((e["tok_index"] for e in em if e["start"] >= d), stream_len)) if d is not None else None
            win = [e for e in em if i_d is not None and i_d - WINDOW <= e["tok_index"] <= i_d]
            for e in em:
                p = per[e["new_id"]]; p["emissions"] += 1; p["reconstructed"] += 1
                if is_broken and i_d is not None and e["tok_index"] <= i_d <= e["tok_index"] + WINDOW:
                    p["emissions_followed_by_divergence"] += 1
                if is_broken:
                    p["emissions_in_broken_answers"] += 1
            if is_broken:
                ids_in_win = sorted({e["new_id"] for e in win})
                for nid in ids_in_win:
                    per[nid]["broken_answers_attributed"] += 1
                    if len(ids_in_win) == 1:
                        per[nid]["broken_answers_unique"] += 1
                if win:
                    nearest = max(e["tok_index"] for e in win)
                    for e in win:
                        if e["tok_index"] == nearest:
                            per[e["new_id"]]["dist_tokens"].append(i_d - nearest)
            per_problem.append({"qid": q, "broken": is_broken, "n_recon": len(em), "n_recorded": r.get("n_new_ids_emitted"), "div_char": d, "i_d": i_d, "window_tokens": [toktext[e["new_id"]] for e in win], "first_window_token": toktext[win[-1]["new_id"]] if win else None, "dist_from_nearest": (i_d - max(e["tok_index"] for e in win)) if win else None})
        for nid, p in per.items():
            p["share_followed_by_divergence"] = (p["emissions_followed_by_divergence"] / p["emissions"]) if p["emissions"] else None
            p["dist_median"] = sorted(p["dist_tokens"])[len(p["dist_tokens"]) // 2] if p["dist_tokens"] else None
        result[run] = {"n_answers": len(arm), "n_broken": len(broken), "positions": "exact (gen_ids)" if exact else "reconstructed from text (BPE context effects; calibrated against recorded counts)", "reconstructed_emissions": recon_total, "recorded_emissions": recorded_total,
                       "broken_with_window": sum(1 for x in per_problem if x["broken"] and x["window_tokens"]), "broken_without_window": sum(1 for x in per_problem if x["broken"] and not x["window_tokens"]),
                       "per_token": per, "per_problem": per_problem}
        print(f"\n=== {run}: answers {len(arm)}, broken {len(broken)}; emissions reconstructed {recon_total} vs recorded {recorded_total}; broken with a merged token in the 30-token window before divergence: {result[run]['broken_with_window']}/{len(broken)}")
        print(f"{'token':22s} {'emis':>5s} {'in_brk':>6s} {'attr':>5s} {'uniq':>5s} {'foll':>5s} {'share':>6s} {'med_dist':>8s}")
        for nid, p in sorted(per.items(), key=lambda kv: -kv[1]["broken_answers_attributed"]):
            print(f"{p['text']!r:22s} {p['emissions']:5d} {p['emissions_in_broken_answers']:6d} {p['broken_answers_attributed']:5d} {p['broken_answers_unique']:5d} {p['emissions_followed_by_divergence']:5d} {('%.2f' % p['share_followed_by_divergence']) if p['share_followed_by_divergence'] is not None else '   -':>6s} {str(p['dist_median']):>8s}")
    (ROOT / a.out).write_text(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
