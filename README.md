# flu-vaccination-antibiotics

Statistical models of the link between **influenza vaccination coverage** and **outpatient antibiotic prescribing** across U.S. states, plus **trend forecasts** of state antibiotic prescribing. Prescribing is a key driver of antimicrobial resistance.

Author: Adekunle Adeoye (ORCID 0009-0006-6442-2992). Status: research code, version 0.1 (December 2026). Not peer reviewed.

## Research questions

1. **Association.** Within the same state over time, is higher influenza vaccination coverage associated with lower outpatient antibiotic prescribing, after removing national year-to-year changes?
2. **Trends.** Where is each state's prescribing rate heading over the next 1–2 years, and how reliable are simple trend forecasts?

## Methods

| Model | Specification |
|---|---|
| Two-way fixed effects | log(prescriptions per 1,000)<sub>state,year</sub> = β·coverage + state effect + year effect; standard errors clustered by state |
| First differences (sensitivity check) | change in log rate = β·change in coverage + year effect |
| Season matching (sensitivity check) | Prescribing in calendar year Y matched to the influenza season ending in Y (main analysis) or starting in Y |
| Pandemic years | 2020–2021 excluded from the regression by default (`--exclude-years`) |
| Trend forecast | Per-state log-linear trend over the last 6 years (2020 excluded), with 80% and 95% prediction intervals; scored by holding out the latest year |

Results are reported as the percent change in prescribing associated with 10 percentage points higher vaccination coverage, with a 95% confidence interval.

**This is an ecological, observational design.** It shows association at the state level, not cause and effect for individuals. Other state factors that change over time, such as stewardship programs, telehealth or insurance, can confound the result.

## Data

| Data | Source | How to get it |
|---|---|---|
| Influenza vaccination coverage, by state and season (age ≥6 months) | CDC FluVaxView, data.cdc.gov dataset `vh55-3he6` | `--download-fluvax` downloads it automatically. The end-of-season (latest month) estimate is used for each season. |
| Outpatient antibiotic prescriptions per 1,000 persons, by state and year | CDC Antimicrobial Resistance & Patient Safety Portal (arpsp.cdc.gov), or Table 4 of CDC's annual outpatient prescribing reports | Export or copy into `data/prescribing_by_state.csv` with columns `state, year, rate_per_1000`, then record the source in `data/SOURCES.md`. CDC revised its prescribing methodology. Do not mix estimates made with the old and revised methods in one series. |

Note: the FluVaxView dataset did not list the 2023–24 season for at least one state when this code was written (December 2026). The code works with whatever seasons are present.

## Quick start

```bash
pip install numpy pandas statsmodels pytest
python -m pytest -q
python run_analysis.py --synthetic              # code check on fake data with a known effect
python run_analysis.py --download-fluvax --prescribing data/prescribing_by_state.csv
```

Outputs go to `results/`:
- `regression_*.csv`
- `trend_forecast_*.csv`
- `trend_backtest_*.csv`
- `coverage_*.csv`

## About the synthetic data

`--synthetic` generates fake states with a built-in effect of −3% per 10 points of coverage. The tests check that the model recovers it, and that it rarely finds an effect when none exists. **Synthetic results are only a code check and must never be reported as findings.**

The synthetic run also shows why the season-matching sensitivity check matters. When the wrong season is matched, a spurious association can appear. Read any result alongside both matchings.

## Known limitations

- About 50 states × 10–14 years: modest statistical power.
- State-level coverage and prescribing are survey and pharmacy estimates with their own error.
- Prescribing for all conditions is used. Respiratory-indication prescribing would be more specific, but it is not available by state from these sources.
- The automatic FluVaxView download uses CDC's public API. Check the first run's output against the CDC website.

## Development note

Parts of this code were written with the help of an AI assistant (Claude, Anthropic). The author reviewed, tested and is responsible for all code and results.

## License

MIT.
