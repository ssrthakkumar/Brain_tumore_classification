"""Run: pytest -q   (no TensorFlow or real data needed)"""
import numpy as np, pandas as pd
from src.data import make_splits
from src.evaluate import wilson_ci, ece, fit_temperature


def _fake(n_groups=120, per=8):
    rows = []
    for g in range(n_groups):
        for i in range(per):
            rows.append((f"p{g}_{i}.png", ["glioma", "meningioma", "notumor", "pituitary"][g % 4], g % 4, g))
    return pd.DataFrame(rows, columns=["path", "label", "label_idx", "patient_id"])


def test_no_group_overlap(tmp_path):
    df = _fake()
    csv = tmp_path / "m.csv"; df[["path", "patient_id"]].to_csv(csv, index=False)
    out = make_splits(df[["path", "label", "label_idx"]], str(csv))
    assert set(out.split) == {"train", "val", "test"}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not set(out[out.split == a].group) & set(out[out.split == b].group)


def test_metrics():
    lo, hi = wilson_ci(45, 51)
    assert 0.76 < lo < 0.77 and 0.94 < hi < 0.95  # matches the paper's Study A check
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 500)
    logits = rng.normal(size=(500, 4)); logits[np.arange(500), y] += 1.0; logits *= 5
    T = fit_temperature(logits, y)
    assert T > 1
