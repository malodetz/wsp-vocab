"""P5' step 0a: tools/export_t3.py row validation (CPU only — no checkpoint is loaded)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import export_t3 as X  # noqa: E402

IDS = np.array([125018, 125019, 125020], dtype=np.int64)


def rows(**extra):
    m = len(IDS)
    base = {"ids": IDS, "E_in": np.zeros((m, 2048), dtype=np.float32), "markov_w1": np.zeros((m, 256), dtype=np.float32), "markov_w2": np.zeros((m, 256), dtype=np.float32)}
    base.update(extra)
    return base


def test_valid_rows_no_disabled():
    ids, dis = X.validate_rows(rows(), untie=False)
    assert ids.tolist() == IDS.tolist() and dis.size == 0


def test_disabled_subset_and_untie_required():
    ids, dis = X.validate_rows(rows(disabled=np.array([125019])), untie=True)
    assert dis.tolist() == [125019]
    with pytest.raises(AssertionError, match="--untie"):
        X.validate_rows(rows(disabled=np.array([125019])), untie=False)
    with pytest.raises(AssertionError, match="subset"):
        X.validate_rows(rows(disabled=np.array([125018, 125999])), untie=True)


def test_nonzero_bias_refused_zero_accepted():
    with pytest.raises(AssertionError, match="non-zero b"):
        X.validate_rows(rows(b=np.array([0.0, -0.8, 0.0])), untie=True)
    ids, dis = X.validate_rows(rows(b=np.zeros(3)), untie=False)
    assert dis.size == 0


def test_shapes_ranges_finite():
    with pytest.raises(AssertionError, match="E_in must be"):
        X.validate_rows({**rows(), "E_in": np.zeros((3, 2560), dtype=np.float32)}, untie=False)
    with pytest.raises(AssertionError, match="reservoir"):
        X.validate_rows({**rows(), "ids": np.array([125017, 125018, 125019])}, untie=False)
    with pytest.raises(AssertionError, match="non-finite"):
        X.validate_rows({**rows(), "markov_w1": np.full((3, 256), np.nan, dtype=np.float32)}, untie=False)
    with pytest.raises(AssertionError, match="duplicate"):
        X.validate_rows({**rows(), "ids": np.array([125018, 125018, 125019])}, untie=False)


def test_cli_disabled_merge(tmp_path, monkeypatch):
    import json

    np.savez(tmp_path / "rows.npz", **rows())
    (tmp_path / "tokens.json").write_text(json.dumps({"V": 128000, "tokens": {"125018": [1, 2]}, "disabled": [125018, 125020], "mode": "replace", "reservoir": [125018, 127999]}))
    calls = {}

    def fake_export(out, r, untie=False, markov=True):
        calls["rows"] = r
        return {"ids": r["ids"].tolist(), "disabled": r["disabled"].tolist(), "n_changed": 0, "tensors": {}}

    monkeypatch.setattr(X, "export", fake_export)
    monkeypatch.setattr("sys.argv", ["export_t3.py", "--out", str(tmp_path / "o"), "--rows", str(tmp_path / "rows.npz"), "--untie", "--disabled", str(tmp_path / "tokens.json")])
    X.main()
    assert calls["rows"]["disabled"].tolist() == [125018, 125020]
    # comma-separated form, merged with an existing 'disabled' array in the npz
    np.savez(tmp_path / "rows2.npz", **rows(disabled=np.array([125020])))
    monkeypatch.setattr("sys.argv", ["export_t3.py", "--out", str(tmp_path / "o"), "--rows", str(tmp_path / "rows2.npz"), "--untie", "--disabled", "125018,125019"])
    X.main()
    assert calls["rows"]["disabled"].tolist() == [125018, 125019, 125020]
