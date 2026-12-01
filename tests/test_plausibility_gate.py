"""P5b' D38: the device-agnostic pieces of the plausibility gate on synthetic tensors (CPU): harmful accounting (own-t1 exact,
off-t1 upper bound split certain / undetermined), the permissive ladder choice, the extended f-ladder, the no-intercept ridge
with document-blocked CV, the D30 threshold family on a regression direction, and the sampling-semantics accounting."""
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.gates.plausibility_gate import (HARMFUL, RATE_MAX, choose_point, f_ladder_ext, harmful_counts, ridge_no_intercept,  # noqa: E402
                                         sampling_semantics, sweep_direction)


def _synthetic():
    D, V = 16, 64
    g = torch.Generator().manual_seed(0)
    t1 = 3
    E0 = torch.randn(V, D, generator=g).to(torch.bfloat16)
    # own-t1 rows: 30 FIT positives, 60 FIT negatives, 20 HOLD positives, 40 HOLD negatives; the row w separates positives
    w = torch.randn(D, generator=g)
    n_pf, n_nf, n_ph, n_nh = 30, 60, 20, 40
    y = torch.cat([torch.ones(n_pf), torch.zeros(n_nf), torch.ones(n_ph), torch.zeros(n_nh)]).long()       # layout: FIT+, FIT-, HOLD+, HOLD-
    spl = torch.cat([torch.zeros(n_pf + n_nf), torch.ones(n_ph + n_nh)]).long()
    score = torch.cat([torch.randn(n_pf + n_ph, generator=g) * 0.3 + 1.0, torch.randn(n_nf + n_nh, generator=g) * 0.3])[torch.cat([torch.arange(0, n_pf), torch.arange(n_pf + n_ph, n_pf + n_ph + n_nf), torch.arange(n_pf, n_pf + n_ph), torch.arange(n_pf + n_ph + n_nf, n_pf + n_ph + n_nf + n_nh)])]
    H = (score[:, None] * w[None, :]).float() + 0.01 * torch.randn(len(score), D, generator=g) + 1.0   # + a constant component (like RMS-normed states)
    # at own-t1 positions the base max logit IS logit(t1) (the store's convention): E0[t1] = w + 3 so that h.E0[t1] > 0 for every row
    E0[t1] = (w + 3.0).to(torch.bfloat16)
    z = (H.to(torch.bfloat16) @ E0[t1]).float()
    # extended blocks: 50 store-sample rows (5 with argmax == t1 -> invalidated), 20 off-T1 rows; their max logit is that of token 7
    HX = 0.1 * torch.randn(50, D, generator=g) + 1.0; ZX = (HX.to(torch.bfloat16) @ E0[7]).float() + 20.0; SX = torch.cat([torch.zeros(30), torch.ones(20)]).long()
    AX = torch.full((50,), 7); AX[:5] = t1
    HO = 0.1 * torch.randn(20, D, generator=g) + 1.0; ZO = (HO.to(torch.bfloat16) @ E0[7]).float() + 20.0; SO = torch.cat([torch.zeros(12), torch.ones(8)]).long()
    logp_seq = torch.where(y == 1, torch.tensor(-0.5), torch.tensor(-3.0))  # positives plausible; negatives p ~ 5%
    logp_seq[n_pf:n_pf + 5] = -6.0   # a few FIT negatives that are harmful (p ~ 0.25%)
    logp_x = torch.linspace(-6, -0.1, 50); logp_o = torch.linspace(-5, -0.2, 20)
    return dict(D=D, E0=E0, t1=t1, w=w, y=y, spl=spl, H=H, z=z, HX=HX, ZX=ZX, SX=SX, AX=AX, HO=HO, ZO=ZO, SO=SO, logp_seq=logp_seq, logp_x=logp_x, logp_o=logp_o, n_pf=n_pf, n_nf=n_nf, n_ph=n_ph, n_nh=n_nh)


def test_harmful_counts_and_upper_bound_split():
    S = _synthetic(); n_pf = S["n_pf"]
    wins_own = torch.zeros(len(S["y"]), dtype=torch.bool); wins_own[:n_pf + 10] = True   # 30 FIT tp + 10 FIT fp (5 harmful)
    wins_x = torch.zeros(50, dtype=torch.bool); wins_x[30:35] = True               # 5 HOLD-sample wins, all P_T(t1) high (undetermined)
    wins_o = torch.zeros(20, dtype=torch.bool); wins_o[0] = True                   # 1 FIT off-sample win, P_T(t1) tiny (certain)
    y_x = torch.where(S["AX"] == S["t1"], -1, 0).long(); valid_x = y_x == 0
    fit = harmful_counts(wins_own, S["y"], S["spl"], S["logp_seq"], wins_x, valid_x, S["SX"], S["logp_x"], wins_o, S["SO"], S["logp_o"], fit=True)
    assert fit["tp"] == 30 and fit["fp_own"] == 10 and fit["harmful_own"] == 5 and fit["fp_ext"] == 1 and fit["harmful_ext_certain"] == 1 and fit["harmful_ext_undetermined"] == 0
    assert fit["emissions"] == 41 and fit["harmful"] == 6 and abs(fit["rate"] - 6 / 41) < 1e-9 and fit["recall"] == 1.0
    hold = harmful_counts(wins_own, S["y"], S["spl"], S["logp_seq"], wins_x, valid_x, S["SX"], S["logp_x"], wins_o, S["SO"], S["logp_o"], fit=False)
    assert hold["tp"] == 0 and hold["fp_own"] == 0 and hold["fp_ext"] == 5 and hold["harmful_ext_undetermined"] == 5 and hold["harmful_ext_certain"] == 0 and hold["rate"] == 1.0


def test_choose_point_is_most_permissive_and_ladder_ext():
    def pt(f, rate, tp):
        return {"f": f, "fit": {"rate": rate, "tp": tp}}
    pts = [pt(0, 0.0, 30), pt(1, 0.0, 35), pt(2, 0.005, 38), pt(3, 0.02, 40), pt(4, 0.004, 41), pt(5, 0.03, 42)]
    assert choose_point(pts, "fit")["f"] == 4  # the last passing point (largest f), not the first
    assert choose_point([pt(0, 0.0, 10)], "fit") is None  # tp < 20
    assert choose_point(None, "fit") is None
    lad = f_ladder_ext(10_000, 100)
    assert lad[0] == 0 and lad[-1] <= 50 and len(lad) > 5 and all(b > a for a, b in zip(lad, lad[1:]))


def test_ridge_recovers_direction_with_doc_blocked_cv():
    D = 8
    g = torch.Generator().manual_seed(1)
    w_true = torch.zeros(D); w_true[2] = 2.0; w_true[5] = -1.0
    X = torch.randn(400, D, generator=g)
    y = X @ w_true + 0.05 * torch.randn(400, generator=g)
    folds = torch.arange(400) % 3
    w, info = ridge_no_intercept(X, y, folds, torch.device("cpu"))
    assert abs(float(w[2]) - 2.0) < 0.1 and abs(float(w[5]) + 1.0) < 0.1 and float(w.abs().sum()) < 3.5
    assert info["lambda_scale"] in (1e-2, 1e-1, 1.0, 10.0) and info["folds"] == 3


def test_sweep_direction_greedy_semantics():
    S = _synthetic()
    blocks = [(S["H"], S["z"]), (S["HX"], S["ZX"]), (S["HO"], S["ZO"])]
    y_x = torch.where(S["AX"] == S["t1"], -1, 0).long(); valid_x = y_x == 0
    pos_fit_mask = torch.cat([((S["y"] == 1) & (S["spl"] == 0)), torch.zeros_like(valid_x), torch.zeros_like(SO := S["SO"], dtype=torch.bool)])  # own FIT positives only (P59)
    neg_fit_mask = torch.cat([((S["y"] == 0) & (S["spl"] == 0)), (valid_x & (S["SX"] == 0)), (S["SO"] == 0)])
    counts = {"n_pos_fit": S["n_pf"], "n_neg_fit_own": S["n_nf"], "n_neg_fit_x": 30, "n_neg_fit_o": 12}
    pts = sweep_direction(S["w"], blocks, S["E0"], S["t1"], pos_fit_mask, neg_fit_mask, counts, S["y"], S["spl"], S["logp_seq"], y_x, valid_x, S["SX"], S["logp_x"], S["SO"], S["logp_o"])
    assert pts and pts[0]["f"] == 0 and all(p["alpha"] > 0 for p in pts)
    f0 = pts[0]["fit"]
    assert f0["tp"] >= 20 and f0["recall"] >= 0.5 and f0["fp_ext"] <= 1          # f = 0: no FIT false emission in own + both samples (up to bf16 noise)
    # NOT asserted: monotonicity of tp in f. The row is quantised to bf16 (the model's arithmetic, D30 rule) and (1-gamma) E0[t1] is
    # O(gamma) while alpha w is O(1), so the quantisation noise on h.U is comparable to the spread of h.w in this 16-dim toy — the
    # real D = 2048 gate has the same mechanism at a smaller relative size (reported, not corrected).
    ch = choose_point(pts, "fit")
    assert ch is not None and ch["fit"]["rate"] <= RATE_MAX and ch["fit"]["tp"] >= 20 and ch["fit"]["recall"] >= 0.5
    # alpha is fixed by the OWN FIT positives only: adding extended (negative-only) blocks must not change it (P59)
    r_own = (S["H"].to(torch.bfloat16) @ S["w"].to(torch.bfloat16)).float() / S["z"]
    alpha_expected = 1.0 / float(r_own[(S["y"] == 1) & (S["spl"] == 0)].mean())
    assert all(abs(p_["alpha"] - alpha_expected) < 1e-6 for p_ in pts)


def test_sampling_semantics_accounting():
    S = _synthetic()
    y_x = torch.where(S["AX"] == S["t1"], -1, 0).long(); valid_x = y_x == 0
    logp_t1 = torch.full((len(S["y"]),), math.log(0.5))
    has_cont = torch.ones(len(S["y"]), dtype=torch.bool)
    out = sampling_semantics(logp_t1, S["logp_seq"], S["y"], S["spl"], has_cont, S["logp_x"], valid_x, S["SX"], S["logp_o"], S["SO"])
    f = out["fit"]
    assert abs(f["expected_true_emissions"] - 30 * math.exp(-0.5)) < 1e-5 and abs(f["expected_false_emissions_own"] - (55 * math.exp(-3.0) + 5 * math.exp(-6.0))) < 1e-5
    assert abs(f["expected_harmful_own"] - 5 * math.exp(-6.0)) < 1e-6 and f["n_pos"] == 30
    assert abs(f["recall"] - math.exp(-0.5)) < 1e-6 and f["expected_off_t1_emissions_ub"] > 0
    assert out["hold"]["n_pos"] == 20 and "keep" in out and "pass_fit" in out
