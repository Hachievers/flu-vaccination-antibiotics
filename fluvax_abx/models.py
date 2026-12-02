"""Statistical models.

1. Two-way fixed-effects panel regression
       log(prescribing rate)_st = b * coverage_st + state_s + year_t + e_st
   with standard errors clustered by state. 100 * (exp(10 b) - 1) is the
   percent change in prescribing associated with a 10-point higher coverage,
   within the same state and after removing national year-to-year changes.

2. First-difference model (sensitivity check):
       d log(rate)_st = b * d coverage_st + year_t + e_st

3. Trend forecasts of each state's prescribing rate: log-linear trend over the
   last n years with 80% and 95% prediction intervals.

This is an ecological (state-level) observational design. It estimates an
association, not a causal effect.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def fixed_effects(panel: pd.DataFrame, exclude_years=()) -> dict:
    d = panel[~panel["year"].isin(exclude_years)].copy()
    d["year_c"] = d["year"].astype(str)
    m = smf.ols("log_rx ~ coverage + C(state) + C(year_c)", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["state"])[0]})
    b, se = m.params["coverage"], m.bse["coverage"]
    lo, hi = b - 1.96 * se, b + 1.96 * se
    pct = lambda x: 100 * (np.exp(10 * x) - 1)
    return dict(model="two-way fixed effects", n_obs=int(m.nobs), n_states=d["state"].nunique(),
                years=f"{d['year'].min()}-{d['year'].max()}", beta=b, se=se, p_value=m.pvalues["coverage"],
                pct_change_per_10pts=pct(b), ci95_low=pct(lo), ci95_high=pct(hi), r2_within=None)


def first_difference(panel: pd.DataFrame, exclude_years=()) -> dict:
    d = panel.sort_values(["state", "year"]).copy()
    d["d_log_rx"] = d.groupby("state")["log_rx"].diff()
    d["d_cov"] = d.groupby("state")["coverage"].diff()
    d["gap"] = d.groupby("state")["year"].diff()
    d = d[(d["gap"] == 1) & ~d["year"].isin(exclude_years)].dropna(subset=["d_log_rx", "d_cov"])
    d["year_c"] = d["year"].astype(str)
    m = smf.ols("d_log_rx ~ d_cov + C(year_c)", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["state"])[0]})
    b, se = m.params["d_cov"], m.bse["d_cov"]
    pct = lambda x: 100 * (np.exp(10 * x) - 1)
    return dict(model="first differences", n_obs=int(m.nobs), n_states=d["state"].nunique(),
                years=f"{d['year'].min()}-{d['year'].max()}", beta=b, se=se, p_value=m.pvalues["d_cov"],
                pct_change_per_10pts=pct(b), ci95_low=pct(b - 1.96 * se), ci95_high=pct(b + 1.96 * se),
                r2_within=None)


def trend_forecast(rx: pd.DataFrame, last_n_years: int = 6, horizon: int = 2,
                   exclude_years=(2020,)) -> pd.DataFrame:
    """Per-state log-linear trend forecasts with prediction intervals."""
    rows = []
    for s, g in rx.groupby("state"):
        g = g[~g["year"].isin(exclude_years)].sort_values("year").tail(last_n_years)
        if len(g) < 4:
            continue
        g = g.assign(log_rx=np.log(g["rx_rate"]), t=g["year"] - g["year"].max())
        m = smf.ols("log_rx ~ t", data=g).fit()
        new = pd.DataFrame({"t": np.arange(1, horizon + 1)})
        for a, tag in ((0.05, "95"), (0.20, "80")):
            pr = m.get_prediction(new).summary_frame(alpha=a)
            new[f"lo{tag}"] = np.exp(pr["obs_ci_lower"].to_numpy())
            new[f"hi{tag}"] = np.exp(pr["obs_ci_upper"].to_numpy())
        new["median"] = np.exp(m.predict(new[["t"]]).to_numpy())
        new["state"] = s
        new["year"] = int(g["year"].max()) + new["t"]
        new["annual_trend_pct"] = 100 * (np.exp(m.params["t"]) - 1)
        rows.append(new)
    return pd.concat(rows, ignore_index=True)[["state", "year", "median", "lo80", "hi80", "lo95", "hi95",
                                               "annual_trend_pct"]]


def backtest_trend(rx: pd.DataFrame, holdout_year: int, last_n_years: int = 6,
                   exclude_years=(2020,)) -> pd.DataFrame:
    """Hold out one year, forecast it from earlier years, and score coverage and error."""
    train = rx[rx["year"] < holdout_year]
    fc = trend_forecast(train, last_n_years, horizon=holdout_year - int(train["year"].max()),
                        exclude_years=exclude_years)
    fc = fc[fc["year"] == holdout_year]
    obs = rx[rx["year"] == holdout_year][["state", "rx_rate"]]
    m = fc.merge(obs, on="state")
    m["abs_pct_error"] = 100 * (m["median"] - m["rx_rate"]).abs() / m["rx_rate"]
    m["in80"] = m["rx_rate"].between(m["lo80"], m["hi80"])
    m["in95"] = m["rx_rate"].between(m["lo95"], m["hi95"])
    return m
