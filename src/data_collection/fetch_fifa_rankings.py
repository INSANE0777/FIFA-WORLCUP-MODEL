"""
Fetch historical FIFA World Rankings (1992-present).
Source: github.com/martj42/fifa_ranking
"""
import os
import pandas as pd

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")
RANKINGS_URL = "https://raw.githubusercontent.com/Dato-Futbol/fifa-ranking/master/ranking_fifa_historical.csv"


def fetch_fifa_rankings():
    """Download historical FIFA rankings as a DataFrame."""
    os.makedirs(RAW_DIR, exist_ok=True)

    print("Downloading FIFA historical rankings...")
    df = pd.read_csv(RANKINGS_URL)
    # Normalize column names to match our expected schema
    df = df.rename(columns={
        "team": "country_full",
        "date": "rank_date",
        "team_short": "country_abrv",
        "total_points": "total_points",
    })
    df["rank_date"] = pd.to_datetime(df["rank_date"])

    # Compute rank within each date
    df["total_points"] = pd.to_numeric(df["total_points"], errors="coerce").fillna(0)
    df["rank"] = df.groupby("rank_date")["total_points"].rank(method="min", ascending=False).astype(int)
    df["previous_points"] = df["total_points"]
    df["rank_change"] = 0

    path = os.path.join(RAW_DIR, "fifa_rankings.csv")
    df.to_csv(path, index=False)
    print(f"  [OK] {len(df):,} ranking entries saved to {path}")
    print(f"  Date range: {df['rank_date'].min().date()} to {df['rank_date'].max().date()}")

    # Show latest ranking for World Cup 2026 teams
    latest = df.sort_values("rank_date").groupby("country_full").last().reset_index()
    wc_teams = [
        "Mexico", "South Africa", "South Korea", "Czech Republic", "Czechia",
        "Canada", "Bosnia and Herzegovina", "Qatar", "Switzerland",
        "Brazil", "Morocco", "Haiti", "Scotland",
        "United States", "USA", "Paraguay", "Australia", "Turkey", "Türkiye",
        "Germany", "Curacao", "Curaçao", "Côte d'Ivoire", "Ivory Coast", "Ecuador",
        "Netherlands", "Japan", "Sweden", "Tunisia",
        "Belgium", "Egypt", "Iran", "IR Iran", "New Zealand",
        "Spain", "Cape Verde", "Cabo Verde", "Saudi Arabia", "Uruguay",
        "France", "Senegal", "Iraq", "Norway",
        "Argentina", "Algeria", "Austria", "Jordan",
        "Portugal", "DR Congo", "Congo DR", "Uzbekistan", "Colombia",
        "England", "Croatia", "Ghana", "Panama",
    ]
    print("\n--- Latest FIFA rankings for WC 2026 teams ---")
    matched = latest[latest["country_full"].isin(wc_teams)].sort_values("rank")
    print(matched[["rank", "country_full", "total_points"]].head(50).to_string(index=False))
    return df


if __name__ == "__main__":
    fetch_fifa_rankings()
