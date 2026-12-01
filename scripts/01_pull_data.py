"""Pull Statcast pitches and catcher framing leaderboards for 2024, 2025, and 2026.

Pulls the same window (April 1 - May 31) in each season, one week at a time,
and saves each week as its own Parquet file. Weeks already on disk are skipped,
so the script can be stopped and rerun without starting over.

Run from the project root:  python scripts/01_pull_data.py
"""

from pathlib import Path

import pandas as pd
from pybaseball import cache, statcast, statcast_catcher_framing

import config

cache.enable()

RAW = Path(config.RAW_DIR)
RAW.mkdir(parents=True, exist_ok=True)

WINDOWS = {
    2024: ("2024-04-01", "2024-05-31"),  # pre-ABS baseline for the 2024 -> 2025 comparison
    2025: ("2025-04-01", "2025-05-31"),
    2026: ("2026-04-01", "2026-05-31"),
}

# Columns needed for the framing model and for data checks.
KEEP = [
    "game_date", "game_year", "game_pk", "game_type",
    "at_bat_number", "pitch_number", "inning",
    "home_team", "away_team",
    "pitcher", "batter", "fielder_2", "umpire",
    "description", "type", "pitch_type", "release_speed",
    "plate_x", "plate_z", "sz_top", "sz_bot",
    "balls", "strikes", "stand", "p_throws",
]


def weekly_chunks(start: str, end: str):
    """Yield (chunk_start, chunk_end) date pairs covering start..end in 7-day blocks."""
    starts = pd.date_range(start, end, freq="7D")
    end_ts = pd.Timestamp(end)
    for s in starts:
        yield s, min(s + pd.Timedelta(days=6), end_ts)


def pull_pitches():
    for season, (start, end) in WINDOWS.items():
        for s, e in weekly_chunks(start, end):
            out = RAW / f"statcast_{s:%Y%m%d}_{e:%Y%m%d}.parquet"
            if out.exists():
                print(f"skip  {out.name} (already pulled)")
                continue
            print(f"pull  {s:%Y-%m-%d} to {e:%Y-%m-%d} ...")
            df = statcast(start_dt=f"{s:%Y-%m-%d}", end_dt=f"{e:%Y-%m-%d}", verbose=False)
            missing = [c for c in KEEP if c not in df.columns]
            if missing:
                print(f"      warning: columns not in this pull: {missing}")
            df = df[[c for c in KEEP if c in df.columns]]
            df.to_parquet(out, index=False)
            print(f"      saved {len(df):,} pitches to {out.name}")


def pull_leaderboards():
    for season in WINDOWS:
        out = RAW / f"framing_leaderboard_{season}.parquet"
        if out.exists():
            print(f"skip  {out.name} (already pulled)")
            continue
        try:
            lb = statcast_catcher_framing(season)
            lb.to_parquet(out, index=False)
            print(f"saved {season} framing leaderboard ({len(lb)} catchers)")
        except Exception as err:  # pybaseball's leaderboard scrapers break when Savant changes
            print(f"could not pull {season} leaderboard: {err}")
            print("      download it from Baseball Savant's catcher framing page instead,")
            print(f"      and save it as framing_leaderboard_{season}.csv in {RAW}")


if __name__ == "__main__":
    pull_leaderboards()  # quick, so run first and confirm it works
    pull_pitches()
