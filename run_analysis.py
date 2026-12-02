"""Influenza vaccination coverage and outpatient antibiotic prescribing across U.S. states.

Real data:
    python run_analysis.py --prescribing data/prescribing_by_state.csv --download-fluvax

Synthetic check (no downloads; output is labelled SYNTHETIC):
    python run_analysis.py --synthetic
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

from fluvax_abx.data import (download_fluvax, end_of_season_coverage, load_prescribing,
                             merge_panel, synthetic_panel)
from fluvax_abx.models import backtest_trend, first_difference, fixed_effects, trend_forecast


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prescribing", help="CSV: state, year, rate per 1,000")
    ap.add_argument("--state-col", default="state")
    ap.add_argument("--year-col", default="year")
    ap.add_argument("--rate-col", default="rate_per_1000")
    ap.add_argument("--fluvax-raw", default="data/fluvax_raw.csv")
    ap.add_argument("--download-fluvax", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--exclude-years", type=int, nargs="*", default=[2020, 2021],
                    help="years dropped from the regression (pandemic disruption)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.synthetic:
        cov, rx = synthetic_panel()
        tag = "SYNTHETIC"
    else:
        raw = download_fluvax(out_csv=a.fluvax_raw) if a.download_fluvax else pd.read_csv(a.fluvax_raw, dtype=str)
        cov = end_of_season_coverage(raw)
        rx = load_prescribing(a.prescribing, a.state_col, a.year_col, a.rate_col)
        tag = "REAL"
    cov.to_csv(os.path.join(a.out, f"coverage_{tag}.csv"), index=False)

    res = []
    for lag in ("season_ending", "season_starting"):
        panel = merge_panel(cov, rx, lag)
        for fn in (fixed_effects, first_difference):
            r = fn(panel, exclude_years=a.exclude_years)
            r["season_match"] = lag
            res.append(r)
    res = pd.DataFrame(res)
    res.to_csv(os.path.join(a.out, f"regression_{tag}.csv"), index=False)
    pd.set_option("display.width", 160)
    print(f"[{tag}] association between flu vaccination coverage and outpatient antibiotic prescribing")
    print(res[["model", "season_match", "n_obs", "n_states", "years", "pct_change_per_10pts",
               "ci95_low", "ci95_high", "p_value"]].round(3).to_string(index=False))

    fc = trend_forecast(rx)
    fc.to_csv(os.path.join(a.out, f"trend_forecast_{tag}.csv"), index=False)
    last = int(rx["year"].max())
    bt = backtest_trend(rx, holdout_year=last)
    bt.to_csv(os.path.join(a.out, f"trend_backtest_{last}_{tag}.csv"), index=False)
    print(f"\nTrend backtest for {last}: median abs % error {bt['abs_pct_error'].median():.1f}; "
          f"80% interval coverage {bt['in80'].mean():.2f}; 95% coverage {bt['in95'].mean():.2f} "
          f"({len(bt)} states)")


if __name__ == "__main__":
    main()
