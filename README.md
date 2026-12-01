# Catcher Framing After ABS Challenges, 2024–2026

MLB introduced the [Automated Ball-Strike (ABS) Challenge System](https://www.mlb.com/news/abs-challenge-system-mlb-2026) for the 2026 season, letting pitchers, catchers, and hitters appeal ball and strike calls. This project asks how much that changed the value of catcher framing, and whether the catchers who framed best before ABS still framed best after it.

Using matched April–May windows from 2024, 2025, and 2026, I estimate each catcher's effect on called strikes with a Bayesian mixed-effects model and compare how those effects change between seasons. The 2024 to 2025 comparison, with both seasons before ABS, serves as a baseline for how much framing estimates normally move from one year to the next.

![Catcher framing effects, 2024 vs 2025 and 2025 vs 2026](figures/framing_compression.png)

## Findings

- The spread of catcher framing effects shrank by about a third in 2026. The standard deviation across catchers fell from 7.8 to 5.3 extra strikes per 1,000 called pitches (ratio 0.68, 95% bootstrap CI 0.52–0.90).
- The same comparison before ABS showed no change. From 2024 to 2025, the ratio was 0.99 (95% CI 0.73–1.30). The two intervals overlap slightly, so I describe the 2026 change as a compression that the baseline does not show, not as a formally tested difference between the two ratios.
- The ordering of catchers was about as stable as in a normal year. The correlation between a catcher's effect in one season and the next was 0.41 before ABS (95% CI 0.17–0.61) and 0.33 across ABS (95% CI 0.12–0.52). ABS reduced how much framing matters more than it reshuffled who frames well.
- Elite framers lost the most. J. C. Escarra, Patrick Bailey, and Austin Hedges were among the top 2025 framers and finished 2026 near average, while weak 2025 framers such as Francisco Álvarez and Edgar Quero moved toward average. Some of this movement is ordinary regression to the mean, which also appears in the baseline, so these names illustrate the compression rather than measure it.

For catcher evaluation, the practical implication is that framing values estimated before 2026 likely overstate a catcher's current framing value, and that the overstatement is largest for the best framers.

| Comparison | Catchers | Spread ratio (95% CI) | Year-to-year correlation (95% CI) |
|---|---|---|---|
| 2024 → 2025, both before ABS | 43 | 0.99 (0.73–1.30) | 0.41 (0.17–0.61) |
| 2025 → 2026, spans ABS arrival | 51 | 0.68 (0.52–0.90) | 0.33 (0.12–0.52) |

Catchers are included in a comparison if they received 500 or more called pitches in both seasons.

## Data

- Pitch-level Statcast data for April 1 through May 31 of 2024, 2025, and 2026, pulled with [pybaseball](https://github.com/jldbc/pybaseball). Regular-season games only, deduplicated on game, at-bat, and pitch number.
- About 235,000 pitches per season, of which about 117,000–120,000 per season were called strikes or balls. Blocked balls, automatic balls and strikes, pitchouts, and all swings are excluded, because the umpire was not judging those pitches.
- Baseball Savant's catcher framing leaderboards for the same windows, used only for validation.

## Method

1. **Expected-strike model.** For each season, a gradient-boosted classifier (scikit-learn) predicts whether a taken pitch is called a strike from horizontal location, vertical location scaled to the batter's strike zone, count, batter side, and pitcher hand. The model never sees the catcher. Predictions are out-of-fold, using five folds grouped by game, so no pitch is scored by a model that trained on it. Out-of-fold AUC was 0.982 (2024), 0.983 (2025), and 0.989 (2026).
2. **Catcher effects.** A Bayesian mixed-effects logistic model (statsmodels, variational Bayes) regresses each called pitch on the expected-strike logit, with random intercepts for catcher and pitcher. Partial pooling shrinks catchers with few pitches toward average.
3. **Translation to strikes.** Each catcher's effect is converted to extra called strikes per 1,000 called pitches by comparing predicted strike probability with and without his effect, over his own pitches.
4. **Comparison.** For each pair of seasons, I compute the correlation of catcher effects and the ratio of their standard deviations, with 95% intervals from 2,000 bootstrap resamples of catchers.

## Validation

My estimates closely track Baseball Savant's framing runs per 1,000 pitches, which come from a different method:

| Season | Catchers | Pearson r | Spearman ρ |
|---|---|---|---|
| 2024 | 66 | 0.97 | 0.97 |
| 2025 | 65 | 0.97 | 0.97 |
| 2026 | 73 | 0.90 | 0.91 |

Savant's own spread across these catchers also fell in 2026, from about 1.4 framing runs per 1,000 pitches in 2024 and 2025 to 1.14 in 2026, roughly 20% smaller. The two measures use different units and methods, so I compare only the direction of change.

## Robustness

The variational fit did not meet its convergence criterion for 2024 and 2026 at 3,000 iterations (2025 converged). To check whether this matters, I compared 2026 estimates at 1,000 and 3,000 iterations. The spread was 5.3 in both runs, and individual catcher estimates in the reported tables changed by at most about 0.6 extra strikes per 1,000 called pitches. The estimates had effectively settled, and more iterations did not change the conclusions. I did not repeat this check for 2024.

## Limitations

- **No umpire effect.** Statcast's `umpire` field is empty for every pitch in all three seasons, so the model cannot separate umpire tendencies from catcher skill. Catchers who happened to work more games with generous or strict umpires will have estimates biased in that direction. Over two months this averages out only partially.
- **Original versus final calls.** Public Statcast data has no field marking ABS challenges, so I cannot tell whether `description` records the umpire's original call or the call after a challenge. Savant's framing leaderboard returned identical values for every catcher whether "Ump. Call Used" was set to Original or Final, so it cannot separate the two either. If, as seems likely, the pitch data records final calls, the 2026 estimates measure net framing value after challenges rather than pure framing. The drop in agreement with Savant in 2026 (0.97 to 0.90) is consistent with that, but it does not prove it.
- **Two-month windows.** Each season covers April and May only. This keeps the comparison matched across seasons but makes individual estimates noisier than full-season estimates would be, which partly explains the modest year-to-year correlations.
- **Strikes, not runs.** Effects are measured in called strikes. I did not convert them to run values, which depend on count.
- **One mechanism, not two.** The project measures how much framing value changed under ABS, not why. Separating changes in umpire behavior, catcher technique, and challenge outcomes would need data that distinguishes original from overturned calls.

## Reproducing the analysis

Requires Python 3.12. Using [uv](https://docs.astral.sh/uv/):

```
uv venv --python 3.12
uv pip install -r requirements.txt
```

Copy `scripts/config_example.py` to `scripts/config.py` and set `RAW_DIR` to where the raw pulls should be saved. Then, from the project root:

```
python scripts/01_pull_data.py        # Statcast pulls, saved as weekly Parquet files
python scripts/02_build_db.py         # DuckDB tables and data checks
python scripts/03_fit_model.py        # expected-strike model, catcher effects, comparisons
python scripts/04_validate_and_chart.py
```

The framing leaderboard scraper in pybaseball no longer works, so the Savant files must be downloaded manually from the [catcher framing leaderboard](https://baseballsavant.mlb.com/leaderboard/catcher-framing). Set the season, regular season only, April 1 through May 31, and the lowest minimum-pitch setting. Click **Update** before **Download CSV**, and save the files in `RAW_DIR` as `framing_leaderboard_2024.csv`, `framing_leaderboard_2025.csv`, and `framing_leaderboard_2026.csv`.

## Repository layout

```
scripts/
  01_pull_data.py           Statcast pulls by week, resumable
  02_build_db.py            builds DuckDB tables from the pulls, prints data checks
  03_fit_model.py           expected-strike model, mixed model, season comparisons
  04_validate_and_chart.py  Savant validation and the chart
  config_example.py         template for the per-machine config.py
sql/
  01_build_tables.sql       deduplication and called-pitch filter
figures/
  framing_compression.png
```

Raw data and the database are not committed. The scripts rebuild them.

---

Justin D. Pierce · justinpierce1208@gmail.com
