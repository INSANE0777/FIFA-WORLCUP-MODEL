"""
Fetch international football match results from 1872 to 2026.
Source: github.com/martj42/international_results (continuously updated)
"""
import os
import pandas as pd
import requests

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")
RESULTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
SHOOTOUTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/shootouts.csv"
FORMER_URL = "https://raw.githubusercontent.com/martj42/international_results/master/former_names.csv"


def fetch_international_results():
    """Download all international match results (1872-present) as a DataFrame."""
    os.makedirs(RAW_DIR, exist_ok=True)

    print("Downloading international match results...")
    df = pd.read_csv(RESULTS_URL)
    df["date"] = pd.to_datetime(df["date"])
    path = os.path.join(RAW_DIR, "international_results.csv")
    df.to_csv(path, index=False)
    print(f"  [OK] {len(df):,} matches saved to {path}")
    print(f"  Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"  Unique teams: {df['home_team'].nunique() + df['away_team'].nunique() - len(set(df['home_team']) & set(df['away_team']))}")
    return df


def fetch_shootouts():
    """Download penalty shootout results."""
    print("Downloading shootout results...")
    df = pd.read_csv(SHOOTOUTS_URL)
    df["date"] = pd.to_datetime(df["date"])
    path = os.path.join(RAW_DIR, "shootouts.csv")
    df.to_csv(path, index=False)
    print(f"  [OK] {len(df):,} shootouts saved to {path}")
    return df


def fetch_former_names():
    """Download former country names mapping (for matching historical data)."""
    print("Downloading former names mapping...")
    df = pd.read_csv(FORMER_URL)
    path = os.path.join(RAW_DIR, "former_names.csv")
    df.to_csv(path, index=False)
    print(f"  [OK] {len(df)} former name mappings saved to {path}")
    return df


if __name__ == "__main__":
    results = fetch_international_results()
    shootouts = fetch_shootouts()
    former = fetch_former_names()

    print("\n--- Sample of recent results ---")
    recent = results.sort_values("date", ascending=False).head(10)
    print(recent[["date", "home_team", "away_team", "home_score", "away_score", "tournament"]].to_string(index=False))
