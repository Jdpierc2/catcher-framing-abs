-- Build the analysis tables from the raw Parquet pulls.
-- {RAW_DIR} is filled in by scripts/02_build_db.py from config.py.

-- All pulled pitches, deduplicated on the pitch's natural key.
CREATE OR REPLACE TABLE pitches AS
SELECT *
FROM read_parquet('{RAW_DIR}/statcast_*.parquet')
WHERE game_type = 'R'
QUALIFY ROW_NUMBER() OVER (
    PARTITION BY game_pk, at_bat_number, pitch_number
    ORDER BY game_pk
) = 1;

-- Pitches the umpire judged: called strikes and balls only.
-- Excludes blocked balls, automatic balls/strikes, pitchouts, and anything swung at.
CREATE OR REPLACE TABLE called_pitches AS
SELECT
    CAST(game_year AS INTEGER)           AS season,
    game_date,
    game_pk,
    at_bat_number,
    pitch_number,
    CAST(fielder_2 AS INTEGER)           AS catcher_id,
    CAST(pitcher AS INTEGER)             AS pitcher_id,
    CAST(batter AS INTEGER)              AS batter_id,
    stand,
    p_throws,
    CAST(balls AS INTEGER)               AS balls,
    CAST(strikes AS INTEGER)             AS strikes,
    plate_x,
    plate_z,
    sz_top,
    sz_bot,
    -- Vertical location scaled to the batter's zone: -1 = bottom, 0 = middle, 1 = top.
    (plate_z - (sz_top + sz_bot) / 2) / ((sz_top - sz_bot) / 2) AS plate_z_norm,
    CASE WHEN description = 'called_strike' THEN 1 ELSE 0 END    AS is_strike
FROM pitches
WHERE description IN ('called_strike', 'ball')
  AND plate_x   IS NOT NULL
  AND plate_z   IS NOT NULL
  AND sz_top    IS NOT NULL
  AND sz_bot    IS NOT NULL
  AND sz_top > sz_bot
  AND fielder_2 IS NOT NULL;
