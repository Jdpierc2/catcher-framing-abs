"""Estimate catcher framing effects for 2024, 2025, and 2026 and compare them.

Step 1. Expected-strike model: for each season, a gradient-boosted classifier
        predicts whether a taken pitch is called a strike from location, count,
        batter side, and pitcher hand. It never sees the catcher. Predictions are
        out-of-fold (5 folds grouped by game), so no pitch is scored by a model
        that trained on it.
Step 2. Catcher effects: a Bayesian mixed-effects logistic model of called strikes
        on the expected-strike logit, with random intercepts for catcher and
        pitcher. Partial pooling shrinks catchers with few pitches toward average.
Step 3. Translation: each catcher's effect is converted to extra called strikes
        per 1,000 called pitches, holding his own pitch mix fixed.
Step 4. Comparison: 2024 -> 2025 (both before ABS) is the baseline for how much
        framing estimates normally change between seasons; 2025 -> 2026 spans the
        arrival of ABS challenges. Bootstrap intervals resample catchers.

Run from the project root:  python scripts/03_fit_model.py
"""

import re
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

import config

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / config.PROCESSED_DIR
DB = PROCESSED / "framing.duckdb"
MIN_PITCHES = 500   # catchers below this in a season are left out of comparisons
MAX_ITER = 3000     # variational fit iterations; 1,000 fell short on the 2026 data
N_BOOT = 2000
PAIRS = [(2024, 2025, "baseline, both pre-ABS"), (2025, 2026, "spans ABS arrival")]

FEATURES = ["plate_x", "plate_z_norm", "balls", "strikes", "batter_right", "pitcher_right"]


def logit(p):
    return np.log(p / (1 - p))


def expit(x):
    return 1 / (1 + np.exp(-x))


def load_called_pitches() -> pd.DataFrame:
    con = duckdb.connect(str(DB), read_only=True)
    df = con.sql("""
        SELECT season, game_pk, catcher_id, pitcher_id,
               plate_x, plate_z_norm, balls, strikes,
               CASE WHEN stand = 'R' THEN 1 ELSE 0 END    AS batter_right,
               CASE WHEN p_throws = 'R' THEN 1 ELSE 0 END AS pitcher_right,
               is_strike
        FROM called_pitches
    """).df()
    con.close()
    return df


def expected_strike_probs(season_df: pd.DataFrame) -> np.ndarray:
    """Out-of-fold expected-strike probabilities, folds grouped by game."""
    X = season_df[FEATURES].to_numpy()
    y = season_df["is_strike"].to_numpy()
    probs = np.zeros(len(season_df))
    for train_idx, test_idx in GroupKFold(n_splits=5).split(X, y, season_df["game_pk"]):
        model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0)
        model.fit(X[train_idx], y[train_idx])
        probs[test_idx] = model.predict_proba(X[test_idx])[:, 1]
    return np.clip(probs, 0.001, 0.999)


def fit_catcher_effects(season_df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Mixed-effects logistic model; returns one row per catcher and whether it converged."""
    model = BinomialBayesMixedGLM.from_formula(
        "is_strike ~ x_logit",
        vc_formulas={"catcher": "0 + C(catcher_id)", "pitcher": "0 + C(pitcher_id)"},
        data=season_df,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = model.fit_vb(minim_opts={"maxiter": MAX_ITER})
    converged = not any("did not converge" in str(w.message) for w in caught)

    re_all = result.random_effects()
    catcher_rows = re_all[re_all.index.str.contains("catcher_id")]
    effects = pd.DataFrame({
        "catcher_id": [int(re.search(r"\[(\d+)", name).group(1)) for name in catcher_rows.index],
        "effect_logit": catcher_rows["Mean"].to_numpy(),
        "effect_sd": catcher_rows["SD"].to_numpy(),
    })

    # Extra strikes per 1,000 called pitches over each catcher's own pitches:
    # predicted strike probability with his effect minus without it.
    b0, b1 = result.fe_mean[0], result.fe_mean[1]
    eta = b0 + b1 * season_df["x_logit"].to_numpy()
    lookup = effects.set_index("catcher_id")["effect_logit"]
    u = season_df["catcher_id"].map(lookup).to_numpy()
    diff = expit(eta + u) - expit(eta)
    per_catcher = (
        pd.DataFrame({"catcher_id": season_df["catcher_id"], "diff": diff})
        .groupby("catcher_id")["diff"]
        .agg(n_called="size", extra_strikes="sum", strikes_per_1000="mean")
        .reset_index()
    )
    per_catcher["strikes_per_1000"] *= 1000
    return effects.merge(per_catcher, on="catcher_id"), converged


def add_names(effects: pd.DataFrame) -> pd.DataFrame:
    try:
        from pybaseball import playerid_reverse_lookup
        names = playerid_reverse_lookup(effects["catcher_id"].unique().tolist(), key_type="mlbam")
        names["catcher_name"] = names["name_first"].str.title() + " " + names["name_last"].str.title()
        names = names.rename(columns={"key_mlbam": "catcher_id"})[["catcher_id", "catcher_name"]]
        return effects.merge(names, on="catcher_id", how="left")
    except Exception as err:
        print(f"could not look up catcher names ({err}); IDs only")
        effects["catcher_name"] = None
        return effects


def bootstrap_ci(a: np.ndarray, b: np.ndarray, stat, rng) -> tuple[float, float]:
    """95% percentile interval for stat(a, b), resampling catchers with replacement."""
    n = len(a)
    draws = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        draws.append(stat(a[idx], b[idx]))
    return tuple(np.percentile(draws, [2.5, 97.5]))


def compare_pairs(effects: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    qualified = effects[effects["n_called"] >= MIN_PITCHES]
    wide = qualified.pivot_table(index=["catcher_id", "catcher_name"], columns="season",
                                 values="strikes_per_1000", dropna=False)
    corr = lambda a, b: np.corrcoef(a, b)[0, 1]
    sd_ratio = lambda a, b: np.std(b, ddof=1) / np.std(a, ddof=1)

    rows = []
    for first, second, label in PAIRS:
        pair = wide[[first, second]].dropna()
        a, b = pair[first].to_numpy(), pair[second].to_numpy()
        rows.append({
            "comparison": f"{first} -> {second}",
            "note": label,
            "catchers": len(pair),
            "correlation": corr(a, b),
            "corr_95ci": "[{:.2f}, {:.2f}]".format(*bootstrap_ci(a, b, corr, rng)),
            f"sd_first": np.std(a, ddof=1),
            f"sd_second": np.std(b, ddof=1),
            "sd_ratio": sd_ratio(a, b),
            "sd_ratio_95ci": "[{:.2f}, {:.2f}]".format(*bootstrap_ci(a, b, sd_ratio, rng)),
        })
    return pd.DataFrame(rows), wide


def main():
    df = load_called_pitches()
    all_effects = []

    for season, season_df in df.groupby("season"):
        season_df = season_df.reset_index(drop=True).copy()
        print(f"\n=== {season}: {len(season_df):,} called pitches ===")

        p = expected_strike_probs(season_df)
        y = season_df["is_strike"].to_numpy()
        print(f"expected-strike model (out-of-fold): AUC {roc_auc_score(y, p):.3f}, "
              f"log loss {log_loss(y, p):.3f}")
        season_df["x_logit"] = logit(p)

        print("fitting mixed-effects model ...")
        effects, converged = fit_catcher_effects(season_df)
        print(f"mixed model converged: {'yes' if converged else 'NO'}")
        effects.insert(0, "season", season)
        all_effects.append(effects)

    effects = add_names(pd.concat(all_effects, ignore_index=True))
    effects.to_csv(PROCESSED / "catcher_effects.csv", index=False)

    con = duckdb.connect(str(DB))
    con.register("effects_df", effects)
    con.execute("CREATE OR REPLACE TABLE catcher_effects AS SELECT * FROM effects_df")
    con.close()

    print(f"\nSpread of catcher effects by season ({MIN_PITCHES}+ called pitches), "
          "extra strikes per 1,000 called pitches:")
    qualified = effects[effects["n_called"] >= MIN_PITCHES]
    print(qualified.groupby("season")["strikes_per_1000"]
          .agg(catchers="size", sd="std").round(1).to_string())

    summary, wide = compare_pairs(effects)
    print("\nSeason-to-season comparison (catchers qualified in both seasons):")
    print(summary.round(2).to_string(index=False))

    pair = wide[[2025, 2026]].dropna().copy()
    pair["change"] = pair[2026] - pair[2025]
    print("\nTop 10 framers in 2025 and how they did in 2026:")
    print(pair.sort_values(2025, ascending=False).head(10).round(1).to_string())
    print("\nBiggest gains and losses, 2025 to 2026:")
    print(pair.sort_values("change").iloc[np.r_[0:5, -5:0]].round(1).to_string())

    wide.columns = [f"s{c}" for c in wide.columns]
    wide.reset_index().to_csv(PROCESSED / "catcher_comparison.csv", index=False)
    summary.to_csv(PROCESSED / "comparison_summary.csv", index=False)
    print(f"\nsaved catcher_effects.csv, catcher_comparison.csv, comparison_summary.csv "
          f"to {PROCESSED}")


if __name__ == "__main__":
    main()
