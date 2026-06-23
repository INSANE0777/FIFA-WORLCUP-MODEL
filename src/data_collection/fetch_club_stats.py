"""
Fetch player club performance statistics from FBref via the soccerdata library.
Covers: goals, assists, xG, xA, minutes, passes, shots, cards, etc.
Leagues: Premier League, La Liga, Bundesliga, Serie A, Ligue 1, + more.

NOTE: Transfermarkt market values are NO LONGER fetched here.
       Market values now come from FotMob player data (fetch_fotmob_player_stats.py).
"""
import os
import pandas as pd

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")

# Major leagues covered by FBref (via soccerdata)
LEAGUES = {
    "ENG-Premier League": "Premier League",
    "ESP-La Liga": "La Liga",
    "GER-Bundesliga": "Bundesliga",
    "ITA-Serie A": "Serie A",
    "FRA-Ligue 1": "Ligue 1",
    "NED-Eredivisie": "Eredivisie",
    "POR-Primeira Liga": "Primeira Liga",
    "MLS": "MLS",
    "SAU-Pro League": "Saudi Pro League",
    "JPN-J1 League": "J1 League",
}

# Seasons to pull (most recent 3)
SEASONS = [2024, 2025, 2026]


def fetch_club_player_stats():
    """
    Fetch player season stats from FBref for all major leagues.
    Returns a combined DataFrame of player statistics.
    """
    try:
        import soccerdata as sd
    except ImportError:
        print("ERROR: soccerdata not installed. Run: pip install soccerdata")
        return pd.DataFrame()

    os.makedirs(RAW_DIR, exist_ok=True)
    all_stats = []

    for league_code, league_name in LEAGUES.items():
        for season in SEASONS:
            print(f"Fetching {league_name} {season}/{season+1}...")
            try:
                fbref = sd.FBref(leagues=league_code, seasons=str(season))
                player_stats = fbref.read_player_season_stats(stat_type="standard")
                if player_stats is not None and not player_stats.empty:
                    player_stats = player_stats.reset_index()
                    player_stats["league"] = league_name
                    player_stats["season"] = f"{season}/{season+1}"
                    all_stats.append(player_stats)
                    print(f"  [OK] {len(player_stats)} player records")
                else:
                    print(f"  [!] No data for {league_name} {season}")
            except Exception as e:
                print(f"  [!] Error: {e}")

    if all_stats:
        df = pd.concat(all_stats, ignore_index=True)
        path = os.path.join(RAW_DIR, "club_player_stats.csv")
        df.to_csv(path, index=False)
        print(f"\n[OK] {len(df):,} player-club-season records saved to {path}")
        print(f"  Leagues: {df['league'].nunique()}")
        return df
    else:
        print("\n[!] No data collected.")
        return pd.DataFrame()


if __name__ == "__main__":
    fetch_club_player_stats()
