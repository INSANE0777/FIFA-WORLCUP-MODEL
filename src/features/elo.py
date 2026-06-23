"""
ELO rating system for international football teams.
Derives ELO ratings from all international match results (1872-2026).
Based on the standard football ELO system (similar to eloratings.net).
"""
import os
import pandas as pd
import numpy as np

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")

# ELO parameters (tuned for international football)
K = 30              # K-factor (volatility of ratings)
HOME_ADVANTAGE = 65 # Home field advantage in ELO points
GOAL_DIFF_WEIGHT = 2  # How much goal difference affects rating change


def expected_score(rating_a, rating_b, home_advantage=HOME_ADVANTAGE):
    """Calculate expected score for team A vs team B (A is home)."""
    ea = 1 / (1 + 10 ** ((rating_b - rating_a - home_advantage) / 400))
    return ea


def elo_update(rating_a, rating_b, score_a, score_b, neutral=False, k=K):
    """
    Update ELO ratings after a match.
    score_a, score_b: goals scored by each team.
    Returns: (new_rating_a, new_rating_b)
    """
    ha = 0 if neutral else HOME_ADVANTAGE
    ea = expected_score(rating_a, rating_b, ha)

    # Actual score: 1 for win, 0.5 for draw, 0 for loss
    if score_a > score_b:
        sa = 1.0
    elif score_a == score_b:
        sa = 0.5
    else:
        sa = 0.0

    # Goal difference multiplier (caps at 5 goals)
    gd = abs(score_a - score_b)
    gd_mult = min(GOAL_DIFF_WEIGHT * (1 if gd <= 1 else 1 + 0.5 * np.log2(gd)), 5)

    change = k * gd_mult * (sa - ea)
    return rating_a + change, rating_b - change


def compute_elo_ratings(results_df, initial_rating=1500):
    """
    Compute ELO ratings for all teams from match history.
    Returns a DataFrame with the latest ELO rating per team.
    """
    df = results_df.sort_values("date").copy()
    # Filter out matches with NaN scores (scheduled but not yet played)
    df = df.dropna(subset=["home_score", "away_score"])
    ratings = {}  # team -> current ELO

    for _, row in df.iterrows():
        home = row["home_team"]
        away = row["away_team"]

        if home not in ratings:
            ratings[home] = initial_rating
        if away not in ratings:
            ratings[away] = initial_rating

        neutral = row.get("neutral", False)
        new_home, new_away = elo_update(
            ratings[home], ratings[away],
            row["home_score"], row["away_score"],
            neutral=neutral
        )
        ratings[home] = new_home
        ratings[away] = new_away

    elo_df = pd.DataFrame([
        {"team": team, "elo": rating}
        for team, rating in ratings.items()
    ]).sort_values("elo", ascending=False)

    return elo_df, ratings


def compute_elo_history(results_df, initial_rating=1500):
    """
    Compute ELO ratings after every match (for time-series features).
    Returns a DataFrame with (date, team, elo) at each match date.
    """
    df = results_df.sort_values("date").copy()
    # Filter out matches with NaN scores (scheduled but not yet played)
    df = df.dropna(subset=["home_score", "away_score"])
    ratings = {}
    history = []

    for _, row in df.iterrows():
        home = row["home_team"]
        away = row["away_team"]
        date = row["date"]

        if home not in ratings:
            ratings[home] = initial_rating
        if away not in ratings:
            ratings[away] = initial_rating

        pre_home = ratings[home]
        pre_away = ratings[away]

        neutral = row.get("neutral", False)
        new_home, new_away = elo_update(
            pre_home, pre_away,
            row["home_score"], row["away_score"],
            neutral=neutral
        )
        ratings[home] = new_home
        ratings[away] = new_away

        history.append({"date": date, "team": home, "elo": new_home, "pre_elo": pre_home, "opponent": away, "venue": "home"})
        history.append({"date": date, "team": away, "elo": new_away, "pre_elo": pre_away, "opponent": home, "venue": "away"})

    return pd.DataFrame(history)


def get_elo_at_date(ratings_history, team, target_date):
    """Get a team's ELO rating as of a specific date."""
    team_hist = ratings_history[ratings_history["team"] == team]
    team_hist = team_hist[team_hist["date"] <= target_date]
    if team_hist.empty:
        return 1500.0
    return team_hist.sort_values("date").iloc[-1]["elo"]


def main():
    results_path = os.path.join(RAW_DIR, "international_results.csv")
    if not os.path.exists(results_path):
        print("ERROR: Run fetch_international_results.py first!")
        return

    results = pd.read_csv(results_path, parse_dates=["date"])
    print(f"Loaded {len(results):,} international matches")

    # Filter to meaningful matches (exclude very early friendlies if desired)
    # Keep all for ELO computation — even friendlies carry information

    elo_df, ratings = compute_elo_ratings(results)

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    elo_path = os.path.join(PROCESSED_DIR, "elo_ratings.csv")
    elo_df.to_csv(elo_path, index=False)
    print(f"\n[OK] ELO ratings saved to {elo_path}")

    # Show WC 2026 teams
    wc_teams = [
        "Mexico", "South Africa", "South Korea", "Czech Republic", "Czechia",
        "Canada", "Bosnia and Herzegovina", "Qatar", "Switzerland",
        "Brazil", "Morocco", "Haiti", "Scotland",
        "United States", "Paraguay", "Australia", "Turkey", "Türkiye",
        "Germany", "Curacao", "Curaçao", "Côte d'Ivoire", "Ivory Coast", "Ecuador",
        "Netherlands", "Japan", "Sweden", "Tunisia",
        "Belgium", "Egypt", "Iran", "New Zealand",
        "Spain", "Cape Verde", "Saudi Arabia", "Uruguay",
        "France", "Senegal", "Iraq", "Norway",
        "Argentina", "Algeria", "Austria", "Jordan",
        "Portugal", "DR Congo", "Congo DR", "Uzbekistan", "Colombia",
        "England", "Croatia", "Ghana", "Panama",
    ]
    print("\n--- ELO ratings for WC 2026 teams ---")
    wc_elo = elo_df[elo_df["team"].isin(wc_teams)].head(50)
    print(wc_elo.to_string(index=False))


if __name__ == "__main__":
    main()
