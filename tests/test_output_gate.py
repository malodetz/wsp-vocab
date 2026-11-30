"""P5' step 2: the output-gate decision logic on synthetic data (CPU, tiny D; no model)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.gates import output_gate as OG  # noqa: E402

V, D = 7, 8
REAL_LINALG = {k: getattr(torch.linalg, k) for k in ("solve", "inv", "lstsq", "pinv")}  # captured at import: the guard tests stub these on the shared torch module


@pytest.fixture(autouse=True)
def _unstubbed_linalg(monkeypatch):
    """The gate is orchestrator-side code (no guard stubs); other test modules install torch.linalg raisers in this process."""
    for k, v in REAL_LINALG.items():
        monkeypatch.setattr(torch.linalg, k, v)


def make(separable: bool, n_pos=1000, n_neg=20000, seed=0, anisotropic=False):
    """Synthetic candidate positions: the t1 row is the argmax by construction (z = h.E0[t1] is the base max logit)."""
    g = torch.Generator().manual_seed(seed)
    E0 = torch.randn(V, D, generator=g).to(torch.bfloat16) * 0.3
    w = torch.randn(D, generator=g)
    w = w / w.norm()
    scale = torch.linspace(0.2, 3.0, D) if anisotropic else torch.ones(D)
    noise = torch.randn(n_pos + n_neg, D, generator=g) * scale
    signal = torch.cat([torch.full((n_pos, 1), 5.0 if separable else 0.25), torch.zeros(n_neg, 1)])
    h = noise + signal * w + 12.0 * E0[1].float()  # t1 = 1; only the positives carry the w signal
    Hb = h.to(torch.bfloat16)
    z = (Hb.float() @ E0[1].float())  # base max logit = logit(t1), ~8 (well above 0 like the real model)
    y = torch.cat([torch.ones(n_pos), torch.zeros(n_neg)]).long()
    fit = torch.zeros(len(y), dtype=torch.bool); fit[: n_pos // 2] = True; fit[n_pos:n_pos + n_neg // 2] = True
    return E0, w, Hb, z, y, fit


def test_fp_ladder_bounded():
    assert OG.fp_ladder(20000, 400)[0] == 0 and OG.fp_ladder(20000, 400)[-1] <= 4 and OG.fp_ladder(10, 1000)[-1] <= 10


def test_sweep_keeps_separable_token():
    E0, w, Hb, z, y, fit = make(True)
    pt, info = OG.sweep_fit(Hb, z, y, fit, E0, 1, w)
    assert pt is not None and pt["fit"]["precision"] >= OG.PRECISION_MIN and pt["fit"]["tp"] >= OG.MIN_TP_FIT, (pt, info)
    hold = ~fit
    hres, U = OG.hold_eval(Hb[hold], z[hold], y[hold], int((y[hold] == 1).sum()), int((y[hold] == 0).sum()), E0, 1, pt, w)
    assert hres["keep"] and hres["precision"] >= 0.99 and hres["recall"] >= 0.3, hres
    assert U.dtype == torch.bfloat16


def test_sweep_rejects_non_separable_token():
    E0, w, Hb, z, y, fit = make(False)
    pt, info = OG.sweep_fit(Hb, z, y, fit, E0, 1, w)
    assert pt is None and "no threshold" in info["reason"]


def recall_at_fp(r, pos_f, fp_rate=0.001):
    n_neg = int((~pos_f).sum()); k = max(1, int(fp_rate * n_neg))
    th = torch.sort(r[~pos_f], descending=True).values[k]
    return float((r[pos_f] > th).float().mean())


def test_lda_direction_beats_mean_diff_on_anisotropic_noise():
    E0, w, Hb, z, y, fit = make(True, seed=3, anisotropic=True)
    Hf, yf = Hb[fit], y[fit]
    pos_f = yf == 1
    diff = Hf[pos_f].float().mean(0) - Hf[~pos_f].float().mean(0)
    folds = torch.arange(len(yf)) % 5
    w_lda, info = OG.lda_fit(Hf, pos_f, folds, D, Hf.device)
    assert set(info) >= {"lambda_scale", "cv_recall_at_precision"}
    r_v1, r_lda = Hf.float() @ diff, Hf.float() @ w_lda
    assert recall_at_fp(r_lda, pos_f) > recall_at_fp(r_v1, pos_f), (recall_at_fp(r_lda, pos_f), recall_at_fp(r_v1, pos_f))
