"""
Updated FIFA World Rankings as of June 11, 2026 (latest official update).
Source: FIFA.com + Sporting News verification
This supplements the historical rankings dataset (1992-2024) with current 2026 data.
"""
import os
import pandas as pd

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")

# June 11, 2026 FIFA Rankings for all 48 World Cup teams
FIFA_RANKINGS_JUNE_2026 = [
    {"rank": 1, "country_full": "Argentina", "total_points": 1877.27, "confederation": "CONMEBOL"},
    {"rank": 2, "country_full": "Spain", "total_points": 1874.71, "confederation": "UEFA"},
    {"rank": 3, "country_full": "France", "total_points": 1870.70, "confederation": "UEFA"},
    {"rank": 4, "country_full": "England", "total_points": 1827.05, "confederation": "UEFA"},
    {"rank": 5, "country_full": "Portugal", "total_points": 1766.18, "confederation": "UEFA"},
    {"rank": 6, "country_full": "Brazil", "total_points": None, "confederation": "CONMEBOL"},
    {"rank": 7, "country_full": "Morocco", "total_points": None, "confederation": "CAF"},
    {"rank": 8, "country_full": "Netherlands", "total_points": None, "confederation": "UEFA"},
    {"rank": 9, "country_full": "Belgium", "total_points": None, "confederation": "UEFA"},
    {"rank": 10, "country_full": "Germany", "total_points": None, "confederation": "UEFA"},
    {"rank": 11, "country_full": "Croatia", "total_points": None, "confederation": "UEFA"},
    {"rank": 13, "country_full": "Colombia", "total_points": None, "confederation": "CONMEBOL"},
    {"rank": 14, "country_full": "Mexico", "total_points": None, "confederation": "CONCACAF"},
    {"rank": 15, "country_full": "Senegal", "total_points": None, "confederation": "CAF"},
    {"rank": 16, "country_full": "Uruguay", "total_points": None, "confederation": "CONMEBOL"},
    {"rank": 17, "country_full": "USA", "total_points": None, "confederation": "CONCACAF"},
    {"rank": 18, "country_full": "Japan", "total_points": None, "confederation": "AFC"},
    {"rank": 19, "country_full": "Switzerland", "total_points": None, "confederation": "UEFA"},
    {"rank": 20, "country_full": "Iran", "total_points": None, "confederation": "AFC"},
    {"rank": 22, "country_full": "Turkey", "total_points": None, "confederation": "UEFA"},
    {"rank": 23, "country_full": "Ecuador", "total_points": None, "confederation": "CONMEBOL"},
    {"rank": 24, "country_full": "Austria", "total_points": None, "confederation": "UEFA"},
    {"rank": 25, "country_full": "South Korea", "total_points": None, "confederation": "AFC"},
    {"rank": 27, "country_full": "Australia", "total_points": None, "confederation": "AFC"},
    {"rank": 28, "country_full": "Algeria", "total_points": None, "confederation": "CAF"},
    {"rank": 29, "country_full": "Egypt", "total_points": None, "confederation": "CAF"},
    {"rank": 30, "country_full": "Canada", "total_points": None, "confederation": "CONCACAF"},
    {"rank": 31, "country_full": "Norway", "total_points": None, "confederation": "UEFA"},
    {"rank": 33, "country_full": "Ivory Coast", "total_points": None, "confederation": "CAF"},
    {"rank": 34, "country_full": "Panama", "total_points": None, "confederation": "CONCACAF"},
    {"rank": 38, "country_full": "Sweden", "total_points": None, "confederation": "UEFA"},
    {"rank": 40, "country_full": "Czechia", "total_points": None, "confederation": "UEFA"},
    {"rank": 41, "country_full": "Paraguay", "total_points": None, "confederation": "CONMEBOL"},
    {"rank": 42, "country_full": "Scotland", "total_points": None, "confederation": "UEFA"},
    {"rank": 45, "country_full": "Tunisia", "total_points": None, "confederation": "CAF"},
    {"rank": 46, "country_full": "DR Congo", "total_points": None, "confederation": "CAF"},
    {"rank": 50, "country_full": "Uzbekistan", "total_points": None, "confederation": "AFC"},
    {"rank": 56, "country_full": "Qatar", "total_points": None, "confederation": "AFC"},
    {"rank": 57, "country_full": "Iraq", "total_points": None, "confederation": "AFC"},
    {"rank": 60, "country_full": "South Africa", "total_points": None, "confederation": "CAF"},
    {"rank": 61, "country_full": "Saudi Arabia", "total_points": None, "confederation": "AFC"},
    {"rank": 63, "country_full": "Jordan", "total_points": None, "confederation": "AFC"},
    {"rank": 64, "country_full": "Bosnia and Herzegovina", "total_points": None, "confederation": "UEFA"},
    {"rank": 67, "country_full": "Cape Verde", "total_points": None, "confederation": "CAF"},
    {"rank": 73, "country_full": "Ghana", "total_points": None, "confederation": "CAF"},
    {"rank": 82, "country_full": "Curacao", "total_points": None, "confederation": "CONCACAF"},
    {"rank": 83, "country_full": "Haiti", "total_points": None, "confederation": "CONCACAF"},
    {"rank": 85, "country_full": "New Zealand", "total_points": None, "confederation": "OFC"},
]

# Name variants mapping (our code uses these names, FIFA uses those)
NAME_MAP = {
    "USA": "United States",
    "Czechia": "Czech Republic",
    "Ivory Coast": "Cote d'Ivoire",
    "South Korea": "Korea Republic",
    "Iran": "IR Iran",
    "Cape Verde": "Cabo Verde",
    "DR Congo": "Congo DR",
    "Curacao": "Curacao",
    "Turkey": "Turkey",
}


def update_fifa_rankings_with_2026():
    """
    Merge the 2026 rankings into the historical FIFA rankings dataset.
    Creates a new entry with rank_date = 2026-06-11 for all 48 WC teams.
    """
    hist_path = os.path.join(RAW_DIR, "fifa_rankings.csv")
    if os.path.exists(hist_path):
        hist_df = pd.read_csv(hist_path, parse_dates=["rank_date"])
        print(f"Loaded historical rankings: {len(hist_df):,} entries")
        print(f"  Date range: {hist_df['rank_date'].min().date()} to {hist_df['rank_date'].max().date()}")
    else:
        hist_df = pd.DataFrame()
        print("No historical rankings found, creating from 2026 data only.")

    # Create 2026 entries
    new_entries = []
    for item in FIFA_RANKINGS_JUNE_2026:
        team = item["country_full"]
        # Also add name variants
        names = [team]
        for our_name, fifa_name in NAME_MAP.items():
            if fifa_name == team:
                names.append(our_name)

        for name in names:
            new_entries.append({
                "country_full": name,
                "total_points": item["total_points"] if item["total_points"] else 0,
                "rank_date": pd.Timestamp("2026-06-11"),
                "rank": item["rank"],
                "country_abrv": "",
                "id": "",
                "id_num": 0,
                "team_short": "",
                "previous_points": 0,
                "rank_change": 0,
            })

    new_df = pd.DataFrame(new_entries)
    combined = pd.concat([hist_df, new_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=["country_full", "rank_date"], keep="last")
    combined = combined.sort_values(["rank_date", "rank"])

    path = os.path.join(RAW_DIR, "fifa_rankings.csv")
    combined.to_csv(path, index=False)
    print(f"\n[OK] Updated FIFA rankings saved: {len(combined):,} entries")
    print(f"  Date range: {combined['rank_date'].min().date()} to {combined['rank_date'].max().date()}")

    # Show latest WC 2026 team rankings
    latest = combined[combined["rank_date"] == pd.Timestamp("2026-06-11")]
    wc_names = [item["country_full"] for item in FIFA_RANKINGS_JUNE_2026]
    wc_latest = latest[latest["country_full"].isin(wc_names)].sort_values("rank")
    print(f"\n--- June 11, 2026 FIFA Rankings for WC teams ---")
    print(wc_latest[["rank", "country_full", "total_points"]].to_string(index=False))

    return combined


if __name__ == "__main__":
    update_fifa_rankings_with_2026()
