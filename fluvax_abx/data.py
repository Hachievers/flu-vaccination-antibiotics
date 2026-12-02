"""Data loading.

1. Influenza vaccination coverage by state and season: CDC FluVaxView, public
   dataset vh55-3he6 on data.cdc.gov ("Influenza Vaccination Coverage for All
   Ages (6+ Months)"). Downloaded through the Socrata API.
2. Outpatient antibiotic prescribing by state and year: CDC Antimicrobial
   Resistance & Patient Safety Portal (arpsp.cdc.gov) or CDC's annual
   outpatient prescribing reports. Export to CSV yourself; column names are
   configurable.
"""
from __future__ import annotations

import io
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

FLUVAX_URL = "https://data.cdc.gov/resource/vh55-3he6.csv"
SEASON_MONTH_ORDER = [7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6]  # seasons run July to June; coverage is cumulative

STATES = {
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut",
    "Delaware", "District of Columbia", "Florida", "Georgia", "Hawaii", "Idaho", "Illinois",
    "Indiana", "Iowa", "Kansas", "Kentucky", "Louisiana", "Maine", "Maryland", "Massachusetts",
    "Michigan", "Minnesota", "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada",
    "New Hampshire", "New Jersey", "New Mexico", "New York", "North Carolina", "North Dakota",
    "Ohio", "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island", "South Carolina",
    "South Dakota", "Tennessee", "Texas", "Utah", "Vermont", "Virginia", "Washington",
    "West Virginia", "Wisconsin", "Wyoming",
}


def download_fluvax(dimension: str = ">=6 Months", out_csv: str | None = None) -> pd.DataFrame:
    """Download raw FluVaxView rows for states, one age group, seasonal influenza."""
    where = ("vaccine='Seasonal Influenza' AND geography_type='States/Local Areas' "
             f"AND dimension_type='Age' AND dimension='{dimension}'")
    q = urllib.parse.urlencode({"$where": where, "$limit": 50000})
    with urllib.request.urlopen(f"{FLUVAX_URL}?{q}", timeout=60) as r:
        raw = pd.read_csv(io.BytesIO(r.read()), dtype=str)
    if out_csv:
        raw.to_csv(out_csv, index=False)
    return raw


def end_of_season_coverage(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per state and season: the last cumulative monthly estimate in the season.

    Returns columns: state, season, season_end_year, coverage (percent), month_used.
    States only (local areas such as cities are dropped).
    """
    d = raw.copy()
    d = d[d["geography"].isin(STATES)]
    d["coverage"] = pd.to_numeric(d["coverage_estimate"], errors="coerce")
    d["month"] = pd.to_numeric(d["month"], errors="coerce")
    d = d.dropna(subset=["coverage", "month"])
    d["order"] = d["month"].map({m: i for i, m in enumerate(SEASON_MONTH_ORDER)})
    d = d.sort_values("order").groupby(["geography", "year_season"], as_index=False).last()
    d["season_end_year"] = d["year_season"].str[:4].astype(int) + 1
    return d.rename(columns={"geography": "state", "year_season": "season", "month": "month_used"})[
        ["state", "season", "season_end_year", "coverage", "month_used"]]


def load_prescribing(path: str, state_col: str = "state", year_col: str = "year",
                     rate_col: str = "rate_per_1000") -> pd.DataFrame:
    """Load outpatient antibiotic prescriptions per 1,000 persons by state and year."""
    d = pd.read_csv(path)
    d = d.rename(columns={state_col: "state", year_col: "year", rate_col: "rx_rate"})
    d["rx_rate"] = pd.to_numeric(d["rx_rate"], errors="coerce")
    d["year"] = pd.to_numeric(d["year"], errors="coerce").astype("Int64")
    d = d[d["state"].isin(STATES)].dropna(subset=["rx_rate", "year"])
    return d[["state", "year", "rx_rate"]]


def merge_panel(coverage: pd.DataFrame, rx: pd.DataFrame, lag: str = "season_ending") -> pd.DataFrame:
    """Join coverage to prescribing.

    lag = "season_ending": prescribing in calendar year Y is matched to the
    season that ends in Y (for example 2022-23 matched to 2023), because most of
    the influenza season (January-May peak) falls in year Y.
    lag = "season_starting": matched to the season that starts in Y (sensitivity check).
    """
    c = coverage.copy()
    c["year"] = c["season_end_year"] if lag == "season_ending" else c["season_end_year"] - 1
    p = rx.merge(c[["state", "year", "coverage", "season"]], on=["state", "year"], how="inner")
    p["log_rx"] = np.log(p["rx_rate"])
    return p.sort_values(["state", "year"]).reset_index(drop=True)


def synthetic_panel(n_states: int = 50, years=range(2011, 2025), effect_per_10pts: float = -0.03,
                    seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fake data with a known effect, for testing only. Never report as real."""
    rng = np.random.default_rng(seed)
    states = sorted(STATES)[:n_states]
    state_fx = rng.normal(np.log(800), 0.25, n_states)
    year_fx = {y: -0.012 * (y - min(years)) + (-0.25 if y == 2020 else 0) for y in years}
    cov_rows, rx_rows = [], []
    for s, sfx in zip(states, state_fx):
        base = rng.uniform(40, 60)
        for y in years:
            cov = base + 0.4 * (y - min(years)) + rng.normal(0, 3)
            cov_rows.append(dict(state=s, season=f"{y-1}-{str(y)[2:]}", season_end_year=y,
                                 coverage=cov, month_used=5))
            lr = sfx + year_fx[y] + effect_per_10pts * cov / 10 + rng.normal(0, 0.03)
            rx_rows.append(dict(state=s, year=y, rx_rate=float(np.exp(lr))))
    return pd.DataFrame(cov_rows), pd.DataFrame(rx_rows)
