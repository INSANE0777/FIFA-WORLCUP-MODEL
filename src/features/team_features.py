"""
Team feature engineering: recent form, head-to-head records,
goals scored/conceded trends, tournament performance.
"""
import os
import pandas as pd
import numpy as np

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")


def compute_team_form(results_df, team, n_matches=10, before_date=None):
    """
    Compute recent form features for a team.
    Returns: dict with form metrics over last N matches.
    """
    # Filter out matches with NaN scores (scheduled but not yet played)
    df = results_df.dropna(subset=["home_score", "away_score"]).copy()

    if before_date is not None:
        df = df[df["date"] < before_date]

    # Get all matches for this team
    team_matches = df[(df["home_team"] == team) | (df["away_team"] == team)].sort_values("date", ascending=False).head(n_matches)

    if team_matches.empty:
        return {
            "win_pct": 0.5, "draw_pct": 0.25, "loss_pct": 0.25,
            "avg_goals_scored": 1.0, "avg_goals_conceded": 1.0,
            "form_points": 1.0,  # points per game (0-3)
        }

    wins = draws = losses = 0
    goals_scored = []
    goals_conceded = []

    for _, m in team_matches.iterrows():
        if m["home_team"] == team:
            gs, gc = m["home_score"], m["away_score"]
        else:
            gs, gc = m["away_score"], m["home_score"]

        goals_scored.append(gs)
        goals_conceded.append(gc)

        if gs > gc:
            wins += 1
        elif gs == gc:
            draws += 1
        else:
            losses += 1

    total = len(team_matches)
    return {
        "win_pct": wins / total,
        "draw_pct": draws / total,
        "loss_pct": losses / total,
        "avg_goals_scored": np.mean(goals_scored),
        "avg_goals_conceded": np.mean(goals_conceded),
        "form_points": (wins * 3 + draws) / total,  # 0-3 scale
        "matches_played": total,
    }


def compute_head_to_head(results_df, team_a, team_b, before_date=None):
    """
    Compute head-to-head record between two teams.
    Returns: dict with H2H stats from team_a's perspective.
    """
    df = results_df.dropna(subset=["home_score", "away_score"]).copy()

    if before_date is not None:
        df = df[df["date"] < before_date]

    h2h = df[
        ((df["home_team"] == team_a) & (df["away_team"] == team_b)) |
        ((df["home_team"] == team_b) & (df["away_team"] == team_a))
    ].sort_values("date")

    if h2h.empty:
        return {
            "h2h_played": 0, "h2h_win_pct": 0.5,
            "h2h_avg_goal_diff": 0.0, "h2h_last_result": None,
        }

    wins = draws = losses = 0
    goal_diffs = []

    for _, m in h2h.iterrows():
        if m["home_team"] == team_a:
            gd = m["home_score"] - m["away_score"]
        else:
            gd = m["away_score"] - m["home_score"]

        goal_diffs.append(gd)
        if gd > 0:
            wins += 1
        elif gd == 0:
            draws += 1
        else:
            losses += 1

    total = len(h2h)
    last = h2h.iloc[-1]
    if last["home_team"] == team_a:
        last_result = f"{last['home_score']}-{last['away_score']}"
    else:
        last_result = f"{last['away_score']}-{last['home_score']}"

    return {
        "h2h_played": total,
        "h2h_win_pct": wins / total,
        "h2h_draw_pct": draws / total,
        "h2h_loss_pct": losses / total,
        "h2h_avg_goal_diff": np.mean(goal_diffs),
        "h2h_last_result": last_result,
        "h2h_last_date": str(last["date"].date()),
    }


def compute_tournament_history(results_df, team, tournament_keywords=None):
    """
    Compute historical performance in major tournaments (World Cup, continental).
    """
    if tournament_keywords is None:
        tournament_keywords = ["FIFA World Cup", "UEFA Euro", "Copa America", "African Cup of Nations", "AFC Asian Cup", "CONCACAF Gold Cup"]

    df = results_df.dropna(subset=["home_score", "away_score"]).copy()
    team_matches = df[(df["home_team"] == team) | (df["away_team"] == team)]

    # Filter to major tournaments
    mask = team_matches["tournament"].str.contains("|".join(tournament_keywords), case=False, na=False)
    tournament_matches = team_matches[mask]

    if tournament_matches.empty:
        return {
            "tournament_played": 0, "tournament_win_pct": 0.5,
            "tournament_avg_goals": 1.0,
        }

    wins = draws = losses = 0
    goals = []

    for _, m in tournament_matches.iterrows():
        if m["home_team"] == team:
            gs, gc = m["home_score"], m["away_score"]
        else:
            gs, gc = m["away_score"], m["home_score"]
        goals.append(gs)
        if gs > gc:
            wins += 1
        elif gs == gc:
            draws += 1
        else:
            losses += 1

    total = len(tournament_matches)
    return {
        "tournament_played": total,
        "tournament_win_pct": wins / total,
        "tournament_avg_goals": np.mean(goals),
    }


def compute_all_team_features(results_df, wc_teams, before_date=None):
    """
    Compute form + tournament history features for all WC 2026 teams.
    Returns a DataFrame.
    """
    all_features = []

    for team in wc_teams:
        form = compute_team_form(results_df, team, n_matches=15, before_date=before_date)
        tournament = compute_tournament_history(results_df, team)

        features = {
            "team": team,
            **form,
            **tournament,
        }
        all_features.append(features)

    df = pd.DataFrame(all_features)
    return df


def main():
    results_path = os.path.join(RAW_DIR, "international_results.csv")
    if not os.path.exists(results_path):
        print("ERROR: Run fetch_international_results.py first!")
        return

    results = pd.read_csv(results_path, parse_dates=["date"])
    print(f"Loaded {len(results):,} international matches")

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

    # Normalize team names to match the dataset
    # The dataset uses specific names — let's check which exist
    all_teams_in_data = set(results["home_team"].unique()) | set(results["away_team"].unique())
    found = [t for t in wc_teams if t in all_teams_in_data]
    missing = [t for t in wc_teams if t not in all_teams_in_data]
    print(f"\nTeams found in data: {len(found)}/{len(wc_teams)}")
    if missing:
        print(f"Missing (may need name normalization): {missing}")

    features = compute_all_team_features(results, found)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    path = os.path.join(PROCESSED_DIR, "team_features.csv")
    features.to_csv(path, index=False)
    print(f"\n[OK] Team features saved to {path}")
    print(features[["team", "win_pct", "form_points", "avg_goals_scored", "tournament_win_pct"]].sort_values("form_points", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
