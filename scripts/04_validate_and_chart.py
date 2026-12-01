"""Check our catcher estimates against Baseball Savant and draw the main chart.

Validation: correlates our extra strikes per 1,000 called pitches with Savant's
framing runs per 1,000 pitches, season by season.

Chart: figures/framing_compression.png, two panels on shared axes,
2024 vs 2025 (baseline) and 2025 vs 2026 (ABS arrives).

Expects in RAW_DIR, downloaded from Savant's catcher framing leaderboard
(regular season, April 1 - May 31, lowest minimum-pitch setting):
    framing_leaderboard_2024.csv, framing_leaderboard_2025.csv,
    framing_leaderboard_2026.csv

Run from the project root:  python scripts/04_validate_and_chart.py
"""

from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config

ROOT = Path(__file__).resolve().parent.parent
RAW = Path(config.RAW_DIR)
PROCESSED = ROOT / config.PROCESSED_DIR
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)
MIN_PITCHES = 500

# Savant's framing leaderboard returns identical values whether "Ump. Call Used" is
# Original or Final, so only one 2026 file is used.
SAVANT_FILES = {
    "2024": (2024, "framing_leaderboard_2024.csv"),
    "2025": (2025, "framing_leaderboard_2025.csv"),
    "2026": (2026, "framing_leaderboard_2026.csv"),
}

# Chart styling (default palette from the dataviz reference instance)
BLUE, INK, INK_2, GRID, AXIS = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def read_savant(path: Path) -> pd.DataFrame:
    # utf-8-sig strips the byte-order mark Savant puts at the start of its CSVs;
    # sep=None sniffs comma or tab.
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = df.columns.str.replace("﻿", "").str.strip().str.strip('"')
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")].dropna(axis=1, how="all")
    df = df.rename(columns={"id": "catcher_id", "player_id": "catcher_id"})
    needed = ["catcher_id", "name", "pitches", "rv_tot"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(f"{path.name} is missing {missing}; its columns are {list(df.columns)}")
    df["savant_rv_per_1000"] = df["rv_tot"] / df["pitches"] * 1000
    return df[["catcher_id", "name", "pitches", "rv_tot", "savant_rv_per_1000"]]


def pitches_caught_in_window() -> pd.DataFrame:
    con = duckdb.connect(str(PROCESSED / "framing.duckdb"), read_only=True)
    df = con.sql("""
        SELECT CAST(game_year AS INTEGER) AS season,
               CAST(fielder_2 AS INTEGER) AS catcher_id,
               COUNT(*) AS our_pitches_caught
        FROM pitches
        WHERE fielder_2 IS NOT NULL
        GROUP BY 1, 2
    """).df()
    con.close()
    return df


def validate(effects: pd.DataFrame) -> None:
    caught = pitches_caught_in_window()
    rows = []
    for label, (season, filename) in SAVANT_FILES.items():
        path = RAW / filename
        if not path.exists():
            print(f"missing {filename}; skipping {label}")
            continue
        savant = read_savant(path)

        # Does the Savant file cover the same window as our pull? Savant counts
        # shadow-zone pitches, a subset of all pitches caught, so the ratio
        # should be well under 1 if the date filter took effect.
        check = savant.merge(caught[caught["season"] == season], on="catcher_id")
        ratio = (check["pitches"] / check["our_pitches_caught"]).median()
        flag = "  <-- larger than our window; re-download with the date filter applied" if ratio > 1 else ""
        print(f"{label}: median Savant pitches / our pitches caught = {ratio:.2f}{flag}")

        ours = effects[(effects["season"] == season) & (effects["n_called"] >= MIN_PITCHES)]
        merged = ours.merge(savant, on="catcher_id")
        rows.append({
            "comparison": label,
            "catchers": len(merged),
            "pearson": merged["strikes_per_1000"].corr(merged["savant_rv_per_1000"]),
            "spearman": merged["strikes_per_1000"].corr(merged["savant_rv_per_1000"], method="spearman"),
            "savant_sd_per_1000": merged["savant_rv_per_1000"].std(),
        })

    if rows:
        table = pd.DataFrame(rows)
        print("\nOur estimates vs Savant framing runs per 1,000 pitches "
              f"(catchers with {MIN_PITCHES}+ called pitches):")
        print(table.round(2).to_string(index=False))
        table.to_csv(PROCESSED / "savant_validation.csv", index=False)


def place_labels(fig, ax, pair, a, b, rows, marker_px=None) -> None:
    """Put each label at the nearby offset that covers the fewest points and other labels."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_box = ax.get_window_extent(renderer)
    points = ax.transData.transform(pair[[a, b]].to_numpy())
    radius = marker_px or 4.0 * fig.dpi / 72  # marker radius in pixels, s=46 is ~6.8pt across
    candidates = [(d * sx, d2 * sy) for d, d2 in ((14, 12), (20, 0), (0, 18), (24, 24), (34, 10))
                  for sx in (1, -1) for sy in (1, -1)]
    placed = []

    for _, r in rows.iterrows():
        best, best_score = None, float("inf")
        for dx, dy in candidates:
            ha = "left" if dx > 0 else "right" if dx < 0 else "center"
            va = "bottom" if dy > 0 else "top" if dy < 0 else "center"
            t = ax.annotate(r["catcher_name"], (r[a], r[b]), xytext=(dx, dy),
                            textcoords="offset points", ha=ha, va=va, fontsize=8.5)
            box = t.get_window_extent(renderer).expanded(1.04, 1.2)
            t.remove()
            covered = sum(box.x0 - radius < x < box.x1 + radius and box.y0 - radius < y < box.y1 + radius
                          for x, y in points)
            clash = sum(box.overlaps(p) for p in placed)
            inside = (axes_box.x0 <= box.x0 and box.x1 <= axes_box.x1
                      and axes_box.y0 <= box.y0 and box.y1 <= axes_box.y1)
            score = covered * 10 + clash * 100 + (0 if inside else 1000) + (abs(dx) + abs(dy)) * 0.01
            if score < best_score:
                best, best_score = (dx, dy, ha, va, box), score
        dx, dy, ha, va, box = best
        ax.annotate(r["catcher_name"], (r[a], r[b]), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va=va, fontsize=8.5, color=INK, zorder=4,
                    arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.6, shrinkA=1, shrinkB=4))
        placed.append(box)


def draw_chart(effects: pd.DataFrame, summary: pd.DataFrame) -> None:
    q = effects[effects["n_called"] >= MIN_PITCHES]
    wide = q.pivot_table(index=["catcher_id", "catcher_name"], columns="season",
                         values="strikes_per_1000").reset_index()

    panels = [(2024, 2025, "Before ABS: 2024 vs 2025"), (2025, 2026, "ABS arrives: 2025 vs 2026")]
    pairs = [wide[["catcher_name", a, b]].dropna() for a, b, _ in panels]
    lim = max(p[[a, b]].abs().max().max() for p, (a, b, _) in zip(pairs, panels)) * 1.1

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2})
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharex=True, sharey=True)

    for ax, pair, (a, b, title), (_, srow) in zip(axes, pairs, panels, summary.iterrows()):
        ax.axhline(0, color=AXIS, lw=1, zorder=1)
        ax.axvline(0, color=AXIS, lw=1, zorder=1)
        ax.plot([-lim, lim], [-lim, lim], color=INK_2, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.scatter(pair[a], pair[b], s=46, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)

        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")

        ax.grid(color=GRID, lw=0.8, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.set_xlabel(f"{a} extra strikes per 1,000 called pitches")
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=INK, pad=24)
        ax.text(0, 1.015,
                f"Spread ratio {srow['sd_ratio']:.2f}, 95% CI {srow['sd_ratio_95ci']} · "
                f"{len(pair)} catchers · correlation {srow['correlation']:.2f}",
                transform=ax.transAxes, va="bottom", fontsize=8.5, color=INK_2)

    axes[0].set_ylabel("Following season, extra strikes per 1,000 called pitches")
    fig.suptitle("Catcher framing effects compressed toward zero when ABS challenges arrived",
                 x=0.06, y=0.985, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.06, 0.005,
             "April 1 - May 31 of each season. Dashed line: same value both seasons. "
             f"Catchers with {MIN_PITCHES}+ called pitches in both seasons. Data: MLB Statcast via pybaseball.",
             fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.955))

    # Label the three best framers of the first season in each panel, after layout
    # is final so label positions can be checked against the drawn points.
    for ax, pair, (a, b, _) in zip(axes, pairs, panels):
        place_labels(fig, ax, pair, a, b, pair.nlargest(3, a))

    out = FIGURES / "framing_compression.png"
    fig.savefig(out, dpi=200, facecolor="white")
    print(f"\nsaved {out}")


def main():
    effects = pd.read_csv(PROCESSED / "catcher_effects.csv")
    summary = pd.read_csv(PROCESSED / "comparison_summary.csv")
    validate(effects)
    draw_chart(effects, summary)


if __name__ == "__main__":
    main()
