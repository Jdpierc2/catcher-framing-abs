"""Build the local DuckDB database from the raw Parquet pulls and run sanity checks.

Rebuilds from scratch each time, so it is safe to rerun on either machine.

Run from the project root:  python scripts/02_build_db.py
"""

from pathlib import Path

import duckdb

import config

ROOT = Path(__file__).resolve().parent.parent
RAW = Path(config.RAW_DIR).as_posix()
PROCESSED = ROOT / config.PROCESSED_DIR
PROCESSED.mkdir(parents=True, exist_ok=True)

con = duckdb.connect(str(PROCESSED / "framing.duckdb"))

sql = (ROOT / "sql" / "01_build_tables.sql").read_text().replace("{RAW_DIR}", RAW)
for statement in sql.split(";"):
    if statement.strip():
        con.execute(statement)

CHECKS = {
    "Pitches and called pitches by season": """
        SELECT p.season, p.pitches, c.called_pitches,
               ROUND(c.called_pitches / p.pitches, 3) AS called_share
        FROM (SELECT CAST(game_year AS INTEGER) AS season, COUNT(*) AS pitches
              FROM pitches GROUP BY 1) p
        JOIN (SELECT season, COUNT(*) AS called_pitches
              FROM called_pitches GROUP BY 1) c USING (season)
        ORDER BY season
    """,
    "League called-strike rate by season": """
        SELECT season, ROUND(AVG(is_strike), 3) AS called_strike_rate
        FROM called_pitches GROUP BY 1 ORDER BY 1
    """,
    "Catchers by season (all, and with 500+ called pitches)": """
        SELECT season,
               COUNT(*) AS catchers,
               COUNT(*) FILTER (WHERE n >= 500) AS catchers_500_plus
        FROM (SELECT season, catcher_id, COUNT(*) AS n
              FROM called_pitches GROUP BY 1, 2)
        GROUP BY 1 ORDER BY 1
    """,
    "Share of pitches with no umpire recorded": """
        SELECT CAST(game_year AS INTEGER) AS season,
               ROUND(AVG(CASE WHEN umpire IS NULL THEN 1 ELSE 0 END), 3) AS umpire_missing
        FROM pitches GROUP BY 1 ORDER BY 1
    """,
    "Descriptions in the raw pull (to confirm what the filter keeps)": """
        SELECT description, COUNT(*) AS n
        FROM pitches GROUP BY 1 ORDER BY n DESC
    """,
}

for title, query in CHECKS.items():
    print(f"\n{title}")
    print(con.sql(query))

con.close()
