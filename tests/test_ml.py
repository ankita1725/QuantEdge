"""Unit tests for Phase 6 anomaly detection (ml.anomaly_detection).

Covers hand-computed golden features, a brute-force plain-Python reference, look-ahead
perturbation tests, determinism and RNG isolation, injected-outlier detection, validation
errors, immutability and warning hygiene.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

import config
from core.data_loader import load_sample
from core.preprocessing import clean_prices
from ml.anomaly_detection import (
    DISCLAIMER,
    FEATURE_COLUMNS,
    AnomalyResult,
    build_anomaly_features,
    detect_anomalies,
    detect_anomalies_for_portfolio,
)
from portfolio.portfolio_manager import compute_portfolio

REAL_WEIGHTS = {"AAPL": 0.4, "MSFT": 0.3, "GOOGL": 0.2, "NVDA": 0.1, "SPY": 0.0}


def _series(n: int = 400, seed: int = 0, vol: float = 0.01) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0.0004, vol, n), index=pd.bdate_range("2021-01-04", periods=n), name="r")


def _std(x: list[float]) -> float:
    m = sum(x) / len(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))


def _brute_features(r: list[float], w: int) -> list[list[float] | None]:
    """Plain-Python reference for every feature row (None while a window is incomplete)."""
    out: list[list[float] | None] = []
    for t in range(len(r)):
        if t < w:
            out.append(None)
            continue
        prior = r[t - w:t]
        sd = _std(prior)
        z = (r[t] - sum(prior) / w) / max(sd, config.ZERO_VOLATILITY_TOLERANCE)
        z = max(-config.ANOMALY_Z_CLIP, min(config.ANOMALY_Z_CLIP, z))
        win = r[t - w + 1:t + 1]
        vol = _std(win)
        g = 1.0
        for x in win:
            g *= 1.0 + x
        levels = [1.0]
        for x in win:
            levels.append(levels[-1] * (1.0 + x))
        dd = levels[-1] / max(levels) - 1.0
        out.append([r[t], z, vol, g - 1.0, dd])
    return out


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
def test_golden_features_hand_computed() -> None:
    r = pd.Series([0.01, -0.02, 0.03, -0.01, 0.02, 0.04, -0.03], index=pd.bdate_range("2022-01-03", periods=7))
    f = build_anomaly_features(r, window=5)
    assert f.iloc[:5].isna().any(axis=1).all()
    row5 = f.iloc[5]  # r = 0.04, prior window = first five returns
    prior_std = math.sqrt(0.00172 / 4.0)  # mean 0.006, squared deviations sum 0.00172
    assert row5["return"] == 0.04
    assert row5["zscore"] == pytest.approx((0.04 - 0.006) / prior_std, abs=1e-12)
    assert row5["rolling_vol"] == pytest.approx(math.sqrt(0.00268 / 4.0), abs=1e-12)  # window [-.02,.03,-.01,.02,.04]
    assert row5["rolling_return"] == pytest.approx(0.98 * 1.03 * 0.99 * 1.02 * 1.04 - 1.0, abs=1e-12)
    assert row5["drawdown"] == pytest.approx(0.0, abs=1e-15)  # level at a window high
    row6 = f.iloc[6]  # r = -0.03 right after a new high -> drawdown is exactly that day's loss
    assert row6["drawdown"] == pytest.approx(-0.03, abs=1e-12)


def test_features_match_plain_python_reference() -> None:
    for seed, w in ((1, 5), (2, 21), (3, 10)):
        s = _series(150, seed=seed, vol=0.02)
        f = build_anomaly_features(s, window=w)
        ref = _brute_features(s.tolist(), w)
        for i, row in enumerate(ref):
            if row is None:
                assert f.iloc[i].isna().any()
            else:
                np.testing.assert_allclose(f.iloc[i].to_numpy(), row, atol=1e-11, rtol=0)
    assert list(f.columns) == list(FEATURE_COLUMNS)


def test_zscore_is_clipped_when_prior_window_is_constant() -> None:
    r = pd.Series([0.001] * 12 + [0.05], index=pd.bdate_range("2022-01-03", periods=13))
    f = build_anomaly_features(r, window=5)
    assert f["zscore"].iloc[-1] == config.ANOMALY_Z_CLIP
    assert np.isfinite(f.dropna().to_numpy()).all()


def test_features_have_no_lookahead() -> None:
    s = _series(300, seed=5)
    base = build_anomaly_features(s, window=21)
    for k in (60, 150, 250):
        t = s.copy()
        t.iloc[k + 1:] = t.iloc[k + 1:] * 3.0 + 0.02  # change only the future of day k
        pert = build_anomaly_features(t, window=21)
        pd.testing.assert_frame_equal(base.iloc[:k + 1], pert.iloc[:k + 1])


def test_build_features_does_not_mutate_input() -> None:
    s = _series(120)
    c = s.copy(deep=True)
    build_anomaly_features(s)
    pd.testing.assert_series_equal(s, c)


# ---------------------------------------------------------------------------
# Model behaviour
# ---------------------------------------------------------------------------
def test_burn_in_and_result_shape() -> None:
    s = _series(300)
    res = detect_anomalies(s, window=21)
    assert isinstance(res, AnomalyResult)
    assert res.params["n_dropped"] == 21
    assert res.features.index[0] == s.index[21]
    assert len(res.features) == len(res.scores) == len(res.is_anomaly) == 279
    assert res.params["n_fitted"] == res.params["n_scored"] == 279
    assert res.disclaimer == DISCLAIMER == "Descriptive flags of statistically unusual observations, not predictions."
    assert res.flagged.index.isin(res.is_anomaly.index[res.is_anomaly]).all()
    assert res.flagged["anomaly_score"].is_monotonic_decreasing
    assert res.params["n_flagged"] == len(res.flagged) == int(res.is_anomaly.sum())


def test_flag_share_is_set_by_contamination() -> None:
    s = _series(600, seed=2)
    for c in (0.01, 0.05, 0.10):
        res = detect_anomalies(s, contamination=c)
        assert abs(res.params["n_flagged"] - c * res.params["n_fitted"]) <= 1.5
    # flagged rows are exactly the highest-scoring ones
    res = detect_anomalies(s, contamination=0.05)
    cutoff = res.scores[res.is_anomaly].min()
    assert (res.scores[~res.is_anomaly] < cutoff).all()


def test_injected_crash_day_is_flagged_and_top_ranked() -> None:
    s = _series(500, seed=11, vol=0.008)
    s.iloc[300] = -0.15
    res = detect_anomalies(s)
    day = s.index[300]
    assert res.is_anomaly[day]
    assert res.scores.idxmax() == day
    assert res.flagged.index[0] == day


def test_deterministic_and_seed_sensitive() -> None:
    s = _series(400, seed=4)
    a, b = detect_anomalies(s), detect_anomalies(s)
    pd.testing.assert_series_equal(a.scores, b.scores)
    pd.testing.assert_series_equal(a.is_anomaly, b.is_anomaly)
    c = detect_anomalies(s, random_state=7)
    assert not np.allclose(a.scores.to_numpy(), c.scores.to_numpy())


def test_global_numpy_rng_untouched_and_no_input_mutation() -> None:
    s = _series(300, seed=6)
    s_copy = s.copy(deep=True)
    np.random.seed(123)
    before = np.random.get_state()
    detect_anomalies(s)
    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    pd.testing.assert_series_equal(s, s_copy)


def test_fit_end_makes_past_scores_independent_of_the_future() -> None:
    s = _series(500, seed=8)
    k = 300
    cut = s.index[k]
    base = detect_anomalies(s, fit_end=cut)
    t = s.copy()
    t.iloc[k + 1:] = t.iloc[k + 1:] * 4.0 - 0.03  # drastically different future
    pert = detect_anomalies(t, fit_end=cut)
    n_train = int((base.features.index <= cut).sum())
    assert base.params["n_fitted"] == pert.params["n_fitted"] == n_train
    assert base.params["fit_end"] == cut
    np.testing.assert_allclose(base.scores.iloc[:n_train].to_numpy(), pert.scores.iloc[:n_train].to_numpy(), atol=1e-12, rtol=0)
    pd.testing.assert_series_equal(base.is_anomaly.iloc[:n_train], pert.is_anomaly.iloc[:n_train])


def test_full_sample_fit_is_in_sample_and_says_so() -> None:
    s = _series(500, seed=8)
    k = 300
    base = detect_anomalies(s)
    t = s.copy()
    t.iloc[k + 1:] = t.iloc[k + 1:] * 4.0 - 0.03
    pert = detect_anomalies(t)
    n = int((base.features.index <= s.index[k]).sum())
    assert not np.allclose(base.scores.iloc[:n].to_numpy(), pert.scores.iloc[:n].to_numpy(), atol=1e-9)
    assert any("in-sample" in w for w in base.warnings)
    assert any("contamination" in w for w in base.warnings)


def test_no_warnings_escape() -> None:
    s = _series(300)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        detect_anomalies(s)
        detect_anomalies(s, fit_end=s.index[200])


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def real_portfolio():
    clean, _ = clean_prices(load_sample().prices)
    return compute_portfolio(clean, REAL_WEIGHTS)


def test_real_data_flags_covid_crash_and_april_2025_rebound(real_portfolio) -> None:
    res = detect_anomalies_for_portfolio(real_portfolio)
    top5 = res.scores.sort_values(ascending=False).index[:5]
    assert all(d.year == 2020 and d.month == 3 for d in top5)
    assert res.is_anomaly[pd.Timestamp("2020-03-16")]  # worst day of the sample
    assert res.is_anomaly[pd.Timestamp("2025-04-09")]  # +13% tariff-pause rally
    assert res.params["n_dropped"] == config.ANOMALY_WINDOW
    expected = real_portfolio.portfolio_returns.loc[res.features.index]
    np.testing.assert_allclose(res.features["return"].to_numpy(), expected.to_numpy(), atol=0, rtol=0)


def test_real_data_features_match_plain_python(real_portfolio) -> None:
    r = real_portfolio.portfolio_returns
    f = build_anomaly_features(r)
    ref = _brute_features(r.tolist(), config.ANOMALY_WINDOW)
    for i in (21, 100, 500, 1000, len(r) - 1):
        np.testing.assert_allclose(f.iloc[i].to_numpy(), ref[i], atol=1e-11, rtol=0)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"window": 4}, "window"),
        ({"window": 21.0}, "integer"),
        ({"window": True}, "integer"),
        ({"contamination": 0.0}, "contamination"),
        ({"contamination": 0.6}, "contamination"),
        ({"contamination": True}, "contamination"),
        ({"contamination": float("nan")}, "contamination"),
        ({"contamination": "0.02"}, "contamination"),
        ({"n_estimators": 5}, "n_estimators"),
        ({"n_estimators": 100.0}, "integer"),
        ({"random_state": -1}, "random_state"),
        ({"random_state": 1.5}, "integer"),
        ({"fit_end": "2021-01-05"}, "training rows"),
        ({"fit_end": "garbage"}, "valid date"),
    ],
)
def test_invalid_parameters_raise(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        detect_anomalies(_series(400), **kwargs)


def test_invalid_returns_raise() -> None:
    s = _series(400)
    with pytest.raises(ValueError, match="Series"):
        detect_anomalies(s.to_numpy())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="empty"):
        detect_anomalies(s.iloc[:0])
    bad = s.copy()
    bad.iloc[10] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        detect_anomalies(bad)
    bad = s.copy()
    bad.iloc[10] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        detect_anomalies(bad)
    bad = s.copy()
    bad.iloc[10] = -1.0
    with pytest.raises(ValueError, match="-100%"):
        detect_anomalies(bad)
    with pytest.raises(ValueError, match="increasing"):
        detect_anomalies(s.iloc[::-1])
    dup = pd.concat([s.iloc[:200], s.iloc[199:]])
    with pytest.raises(ValueError, match="unique"):
        detect_anomalies(dup)
    with pytest.raises(ValueError, match="feature rows"):
        detect_anomalies(s.iloc[:100])


def test_constant_returns_raise_clear_error() -> None:
    flat = pd.Series(0.001, index=pd.bdate_range("2021-01-04", periods=300))
    with pytest.raises(ValueError, match="zero variance"):
        detect_anomalies(flat)
