# Copy this file to scripts/config.py on each machine and edit the paths.
# config.py is in .gitignore, so each machine keeps its own copy.

# Google Drive folder for the raw Parquet pulls (shared across machines).
# Check the drive letter in File Explorer; Google Drive for desktop often uses G:.
RAW_DIR = "G:/My Drive/catcher-framing-abs/raw"

# Local folder for the DuckDB database (never on Drive).
PROCESSED_DIR = "data/processed"
