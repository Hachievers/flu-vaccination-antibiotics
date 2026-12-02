import numpy as np
import pandas as pd

from fluvax_abx.data import end_of_season_coverage, merge_panel, synthetic_panel
from fluvax_abx.models import backtest_trend, fixed_effects, trend_forecast


def test_fixed_effects_recovers_known_effect():
    cov, rx = synthetic_panel(effect_per_10pts=-0.03, seed=1)
    r = fixed_effects(merge_panel(cov, rx), exclude_years=(2020,))
    true_pct = 100 * (np.exp(-0.03) - 1)
    assert r["ci95_low"] <= true_pct <= r["ci95_high"]


def test_null_effect_not_detected_often():
    hits = 0
    for s in range(10):
        cov, rx = synthetic_panel(effect_per_10pts=0.0, seed=100 + s)
        r = fixed_effects(merge_panel(cov, rx), exclude_years=(2020,))
        hits += r["p_value"] < 0.05
    assert hits <= 3


def test_end_of_season_picks_latest_month():
    raw = pd.DataFrame({
        "geography": ["Alabama"] * 3, "year_season": ["2022-23"] * 3,
        "month": ["9", "12", "4"], "coverage_estimate": ["10", "30", "45"]})
    out = end_of_season_coverage(raw)
    assert out.loc[0, "coverage"] == 45 and out.loc[0, "season_end_year"] == 2023


def test_trend_forecast_and_backtest_shapes():
    _, rx = synthetic_panel(seed=2)
    fc = trend_forecast(rx, horizon=2)
    assert set(fc["year"]) == {rx["year"].max() + 1, rx["year"].max() + 2}
    assert (fc["lo95"] <= fc["median"]).all() and (fc["median"] <= fc["hi95"]).all()
    bt = backtest_trend(rx, holdout_year=int(rx["year"].max()))
    assert len(bt) > 0


def test_july_is_start_of_season_not_end():
    raw = pd.DataFrame({
        "geography": ["Georgia"] * 3, "year_season": ["2022-23"] * 3,
        "month": ["7", "12", "5"], "coverage_estimate": ["0.6", "37.2", "43.9"]})
    out = end_of_season_coverage(raw)
    assert out.loc[0, "coverage"] == 43.9
