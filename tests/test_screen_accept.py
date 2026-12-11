"""P7' D44 / D41 scorers on synthetic run directories (no model): the promotion and acceptance booleans."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.eval.screen_score as S  # noqa: E402
import src.eval.accept_score as A  # noqa: E402


def _write_run(d: Path, rows):
    d.mkdir(parents=True, exist_ok=True)
    with (d / "outputs.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _row(qid, ids, nfe, pass_=False):
    return {"question_id": qid, "out_tokens": len(ids), "truncated": False, "nfe": {"nfe_tgt": nfe, "tau": len(ids) / nfe}, "gen_ids": ids, "text": ""}


def test_d44_rules(tmp_path, monkeypatch):
    import src.eval.metrics as M
    monkeypatch.setattr(M, "ROOT", tmp_path)
    monkeypatch.setattr(S, "ROOT", tmp_path)
    monkeypatch.setattr(S, "SCREEN", tmp_path / "screen_set.json")
    (tmp_path / "runs").mkdir()
    R = tmp_path / "runs"
    clean = list(range(5000, 5000 + 3000))
    loop = clean + [7] * 3000
    (tmp_path / "screen_set.json").write_text(json.dumps({"loopers": ["L1"], "nonloopers": ["N1"]}))
    _write_run(R / "a0", [_row("L1", loop, 1000), _row("N1", clean, 600, True)])
    (R / "a0" / "custom_outputs_codegeneration_output_eval_all.json").write_text(json.dumps([{"question_id": "N1", "graded_list": [True]}]))
    (R / "a0" / "metrics.json").write_text("{}")
    a0 = S.score("a0")
    # arm: the looper no longer loops (loop share 0), the non-looper still passes, fewer forwards
    _write_run(R / "arm", [_row("L1", clean, 600), _row("N1", clean, 600, True)])
    (R / "arm" / "custom_outputs_codegeneration_output_eval_all.json").write_text(json.dumps([{"question_id": "N1", "graded_list": [True]}]))
    arm = S.score("arm")
    d = S.d44(arm, a0)
    assert d["promoted"] and d["loop_share_rel"] == 0.0 and d["pass_nonloopers_ok"] and d["forwards_lower"]
    # arm that breaks the non-looper: not promoted
    _write_run(R / "bad", [_row("L1", clean, 600), _row("N1", clean, 600, False)])
    (R / "bad" / "custom_outputs_codegeneration_output_eval_all.json").write_text(json.dumps([{"question_id": "N1", "graded_list": [False]}]))
    assert not S.d44(S.score("bad"), a0)["promoted"]
    # arm with equal forwards per solve (1200 / 2 vs 1600 / 2): promoted only if lower — here it IS lower (600 < 800)
    assert S.d44(arm, a0)["forwards_lower"] is True


def test_d41_rule(tmp_path, monkeypatch):
    import src.eval.metrics as M
    monkeypatch.setattr(M, "ROOT", tmp_path); monkeypatch.setattr(A, "ROOT", tmp_path)
    (tmp_path / "runs").mkdir()
    R = tmp_path / "runs"
    clean = list(range(5000, 5000 + 2000))
    # A0 on 2 problems: one pass, one truncating looper; 1600 forwards for 1 solve
    _write_run(R / "a0", [_row("p", clean, 500, True), _row("q", clean + [7] * 2000, 1100)])
    (R / "a0" / "custom_outputs_codegeneration_output_eval_all.json").write_text(json.dumps([{"question_id": "p", "graded_list": [True]}, {"question_id": "q", "graded_list": [False]}]))
    (R / "a0" / "config.json").write_text(json.dumps({"part": "dev_edit"}))
    b = A.run_stats("a0")
    assert b["pass@1"] == 0.5 and b["forwards_per_solve"] == 1600 and b["loop_label"] == 1
    # arm: same pass, 1200 forwards -> ratio 0.75 <= 0.80 -> accepted
    _write_run(R / "arm", [_row("p", clean, 500, True), _row("q", clean, 700)])
    (R / "arm" / "custom_outputs_codegeneration_output_eval_all.json").write_text(json.dumps([{"question_id": "p", "graded_list": [True]}, {"question_id": "q", "graded_list": [False]}]))
    a = A.run_stats("arm")
    assert a["forwards_per_solve"] == 1200 and a["loop_label"] == 0
    assert a["forwards_per_solve"] <= 0.8 * b["forwards_per_solve"]
