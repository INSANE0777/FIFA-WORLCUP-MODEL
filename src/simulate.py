"""
Main pipeline runner for the World Cup 2026 Predictor.
Executes the full pipeline: data collection -> features -> model training -> simulation.

Usage:
    python src/simulate.py --steps all        # Full pipeline
    python src/simulate.py --steps fetch       # Just data collection
    python src/simulate.py --steps features    # Just feature engineering
    python src/simulate.py --steps train       # Just model training
    python src/simulate.py --steps simulate    # Just tournament simulation
    python src/simulate.py --steps simulate --n-sims 50000  # Custom sim count
"""
import os
import sys
import json
import argparse
import pandas as pd
import numpy as np

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.data_collection.fetch_international_results import (
    fetch_international_results, fetch_shootouts, fetch_former_names
)
from src.data_collection.fetch_fifa_rankings import fetch_fifa_rankings
from src.features.elo import compute_elo_ratings, compute_elo_history
from src.features.team_features import compute_all_team_features
from src.features.player_features import compute_team_player_strength
from src.models.xgb_model import (
    build_match_features, train_model, save_models, load_models,
    predict_match, FEATURE_COLS
)
from src.engine.tournament import WorldCupSimulator, load_groups

RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
PREDICTIONS_DIR = os.path.join(PROJECT_ROOT, "data", "predictions")

# WC 2026 team names (normalized to match international results dataset)
WC_TEAMS = [
    "Mexico", "South Africa", "South Korea", "Czech Republic",
    "Canada", "Bosnia and Herzegovina", "Qatar", "Switzerland",
    "Brazil", "Morocco", "Haiti", "Scotland",
    "United States", "Paraguay", "Australia", "Turkey",
    "Germany", "Curacao", "Ivory Coast", "Ecuador",
    "Netherlands", "Japan", "Sweden", "Tunisia",
    "Belgium", "Egypt", "Iran", "New Zealand",
    "Spain", "Cape Verde", "Saudi Arabia", "Uruguay",
    "France", "Senegal", "Iraq", "Norway",
    "Argentina", "Algeria", "Austria", "Jordan",
    "Portugal", "DR Congo", "Uzbekistan", "Colombia",
    "England", "Croatia", "Ghana", "Panama",
]


def step_fetch_data():
    """Step 1: Download all raw data."""
    print("\n" + "=" * 60)
    print("STEP 1: DATA COLLECTION")
    print("=" * 60)

    # International results
    results = fetch_international_results()
    shootouts = fetch_shootouts()
    former = fetch_former_names()

    # FIFA rankings
    try:
        fetch_fifa_rankings()
    except Exception as e:
        print(f"[!] FIFA rankings fetch failed: {e}")

    # Player ratings (optional — may take a while with rate limits)
    print("\nNOTE: Player ratings fetch from SoFIFA may take ~3 minutes due to rate limits.")
    print("Run src/data_collection/fetch_player_ratings.py separately if needed.")
    # from src.data_collection.fetch_player_ratings import fetch_all_squads
    # fetch_all_squads()

    print("\n[OK] Data collection complete!")


def step_build_features():
    """Step 2: Build engineered features."""
    print("\n" + "=" * 60)
    print("STEP 2: FEATURE ENGINEERING")
    print("=" * 60)

    os.makedirs(PROCESSED_DIR, exist_ok=True)

    # Load international results
    results_path = os.path.join(RAW_DIR, "international_results.csv")
    if not os.path.exists(results_path):
        print("ERROR: No international results. Run --steps fetch first.")
        return
    results = pd.read_csv(results_path, parse_dates=["date"])
    print(f"Loaded {len(results):,} international matches")

    # ELO ratings
    print("\nComputing ELO ratings...")
    elo_df, elo_ratings = compute_elo_ratings(results)
    elo_df.to_csv(os.path.join(PROCESSED_DIR, "elo_ratings.csv"), index=False)
    print(f"[OK] ELO ratings for {len(elo_df)} teams saved")

    # ELO history (for feature engineering)
    print("Computing ELO history (for match features)...")
    elo_hist = compute_elo_history(results)
    elo_hist.to_csv(os.path.join(PROCESSED_DIR, "elo_history.csv"), index=False)
    print(f"[OK] ELO history saved ({len(elo_hist):,} records)")

    # Team features (form, tournament history)
    print("\nComputing team form features...")
    found_teams = [t for t in WC_TEAMS if t in set(results["home_team"]) | set(results["away_team"])]
    team_features = compute_all_team_features(results, found_teams)
    team_features.to_csv(os.path.join(PROCESSED_DIR, "team_features.csv"), index=False)
    print(f"[OK] Team features for {len(team_features)} teams saved")

    # Player strength (if player ratings exist)
    ratings_path = os.path.join(RAW_DIR, "player_ratings.csv")
    if os.path.exists(ratings_path):
        print("\nComputing player strength features...")
        ratings = pd.read_csv(ratings_path)
        strength = compute_team_player_strength(ratings)
        strength.to_csv(os.path.join(PROCESSED_DIR, "player_strength.csv"), index=False)
        print(f"[OK] Player strength for {len(strength)} teams saved")
    else:
        print("\n[!] No player ratings found. Run fetch_player_ratings.py for player features.")

    print("\n[OK] Feature engineering complete!")


def step_train_model():
    """Step 3: Train XGBoost model."""
    print("\n" + "=" * 60)
    print("STEP 3: MODEL TRAINING")
    print("=" * 60)

    results_path = os.path.join(RAW_DIR, "international_results.csv")
    if not os.path.exists(results_path):
        print("ERROR: No international results. Run --steps fetch first.")
        return

    results = pd.read_csv(results_path, parse_dates=["date"])

    # Load ELO history
    elo_hist_path = os.path.join(PROCESSED_DIR, "elo_history.csv")
    if os.path.exists(elo_hist_path):
        elo_hist = pd.read_csv(elo_hist_path, parse_dates=["date"])
    else:
        print("Computing ELO history...")
        elo_hist = compute_elo_history(results)

    # Load player strength
    ps_path = os.path.join(PROCESSED_DIR, "player_strength.csv")
    player_strength = pd.read_csv(ps_path) if os.path.exists(ps_path) else None

    # Load FIFA rankings
    fifa_path = os.path.join(RAW_DIR, "fifa_rankings.csv")
    fifa_rankings = pd.read_csv(fifa_path, parse_dates=["rank_date"]) if os.path.exists(fifa_path) else None

    # Build features
    print("\nBuilding match features (this may take several minutes)...")
    features = build_match_features(results, elo_hist, player_strength, fifa_rankings)
    features_path = os.path.join(PROCESSED_DIR, "match_features.csv")
    features.to_csv(features_path, index=False)
    print(f"[OK] {len(features):,} match features saved to {features_path}")

    # Train
    print("\nTraining XGBoost models...")
    outcome, gh, ga = train_model(features, min_year=2000)
    save_models(outcome, gh, ga)

    print("\n[OK] Model training complete!")


def step_simulate(n_sims=10000):
    """Step 4: Run Monte Carlo tournament simulation."""
    print("\n" + "=" * 60)
    print(f"STEP 4: TOURNAMENT SIMULATION ({n_sims:,} simulations)")
    print("=" * 60)

    # Load models
    models = load_models()
    if models is None:
        print("ERROR: No trained models. Run --steps train first.")
        return

    outcome_model = models["outcome_model"]
    goals_home_model = models["goals_home_model"]
    goals_away_model = models["goals_away_model"]

    # Load processed data for prediction
    elo_path = os.path.join(PROCESSED_DIR, "elo_ratings.csv")
    ps_path = os.path.join(PROCESSED_DIR, "player_strength.csv")
    fifa_path = os.path.join(RAW_DIR, "fifa_rankings.csv")
    results_path = os.path.join(RAW_DIR, "international_results.csv")

    elo_df = pd.read_csv(elo_path) if os.path.exists(elo_path) else None
    ps_df = pd.read_csv(ps_path) if os.path.exists(ps_path) else None
    fifa_df = pd.read_csv(fifa_path, parse_dates=["rank_date"]) if os.path.exists(fifa_path) else None
    results = pd.read_csv(results_path, parse_dates=["date"]) if os.path.exists(results_path) else None

    elo_dict = dict(zip(elo_df["team"], elo_df["elo"])) if elo_df is not None else {}
    ps_dict = {row["team"]: row.to_dict() for _, row in ps_df.iterrows()} if ps_df is not None else {}

    # Get latest FIFA rank per team
    fifa_dict = {}
    if fifa_df is not None:
        latest = fifa_df.sort_values("rank_date").groupby("country_full").last().reset_index()
        for _, row in latest.iterrows():
            fifa_dict[row["country_full"]] = int(row["rank"])

    # Form cache
    form_cache = {}
    def get_form(team):
        if team in form_cache:
            return form_cache[team]
        if results is None:
            form = {"form_points": 1.0, "avg_goals_scored": 1.0, "avg_goals_conceded": 1.0}
        else:
            team_matches = results[(results["home_team"] == team) | (results["away_team"] == team)].sort_values("date", ascending=False).head(10)
            if team_matches.empty:
                form = {"form_points": 1.0, "avg_goals_scored": 1.0, "avg_goals_conceded": 1.0}
            else:
                wins = draws = 0
                gs_list = []
                gc_list = []
                for _, m in team_matches.iterrows():
                    if m["home_team"] == team:
                        gs, gc = m["home_score"], m["away_score"]
                    else:
                        gs, gc = m["away_score"], m["home_score"]
                    gs_list.append(gs)
                    gc_list.append(gc)
                    if gs > gc: wins += 1
                    elif gs == gc: draws += 1
                total = len(team_matches)
                form = {"form_points": (wins * 3 + draws) / total, "avg_goals_scored": np.mean(gs_list), "avg_goals_conceded": np.mean(gc_list)}
        form_cache[team] = form
        return form

    # Name variant helper
    def get_fifa_rank(team):
        variants = {
            "United States": ["United States", "USA"],
            "Turkey": ["Turkey", "Türkiye"],
            "Czech Republic": ["Czech Republic", "Czechia"],
            "Ivory Coast": ["Côte d'Ivoire", "Ivory Coast"],
            "South Korea": ["Korea Republic", "South Korea"],
            "Iran": ["IR Iran", "Iran"],
            "Cape Verde": ["Cape Verde", "Cabo Verde"],
            "DR Congo": ["DR Congo", "Congo DR"],
            "Curacao": ["Curaçao", "Curacao"],
        }
        for v in variants.get(team, [team]):
            if v in fifa_dict:
                return fifa_dict[v]
        return 100

    # Prediction function
    def predict_fn(home, away):
        home_elo = elo_dict.get(home, 1500)
        away_elo = elo_dict.get(away, 1500)
        home_form = get_form(home)
        away_form = get_form(away)
        home_ps = ps_dict.get(home, {})
        away_ps = ps_dict.get(away, {})

        feats = {
            "neutral": 0,
            "elo_home": home_elo,
            "elo_away": away_elo,
            "elo_diff": home_elo - away_elo,
            "elo_diff_adj": (home_elo + 65) - away_elo,
            "fifa_rank_home": get_fifa_rank(home),
            "fifa_rank_away": get_fifa_rank(away),
            "fifa_rank_diff": get_fifa_rank(away) - get_fifa_rank(home),
            "form_home": home_form["form_points"],
            "form_away": away_form["form_points"],
            "form_diff": home_form["form_points"] - away_form["form_points"],
            "goals_scored_home": home_form["avg_goals_scored"],
            "goals_conceded_home": home_form["avg_goals_conceded"],
            "goals_scored_away": away_form["avg_goals_scored"],
            "goals_conceded_away": away_form["avg_goals_conceded"],
            "h2h_played": 0,
            "h2h_win_pct": 0.5,
            "h2h_avg_gd": 0.0,
            "player_rating_home": home_ps.get("top_11_avg", 70),
            "player_rating_away": away_ps.get("top_11_avg", 70),
            "player_rating_diff": home_ps.get("top_11_avg", 70) - away_ps.get("top_11_avg", 70),
            "fwd_rating_home": home_ps.get("fwd_avg", 70),
            "fwd_rating_away": away_ps.get("fwd_avg", 70),
            "def_rating_home": home_ps.get("def_avg", 70),
            "def_rating_away": away_ps.get("def_avg", 70),
            "gk_rating_home": home_ps.get("gk_rating", 70),
            "gk_rating_away": away_ps.get("gk_rating", 70),
        }
        return predict_match(outcome_model, goals_home_model, goals_away_model, feats)

    # Run simulation
    groups = load_groups()
    sim = WorldCupSimulator(groups, predict_fn)
    stats = sim.run_monte_carlo(n_simulations=n_sims)

    # Save results
    os.makedirs(PREDICTIONS_DIR, exist_ok=True)
    results_list = []
    for team, s in sorted(stats.items(), key=lambda x: x[1]["winner"], reverse=True):
        results_list.append({"team": team, **s})

    pred_path = os.path.join(PREDICTIONS_DIR, "tournament_predictions.json")
    with open(pred_path, "w") as f:
        json.dump(results_list, f, indent=2)

    csv_path = os.path.join(PREDICTIONS_DIR, "tournament_predictions.csv")
    pd.DataFrame(results_list).to_csv(csv_path, index=False)

    # Print results
    print(f"\n{'='*70}")
    print(f"World Cup 2026 — Win Probabilities ({n_sims:,} simulations)")
    print(f"{'='*70}")
    print(f"{'Team':30s} {'Win':>6s} {'Final':>6s} {'Semi':>6s} {'QF':>6s} {'R16':>6s} {'Group':>6s}")
    print("-" * 70)
    for r in results_list[:25]:
        print(f"{r['team']:30s} {r['winner']:>5.1%} {r['final']:>5.1%} {r['semifinals']:>5.1%} {r['quarterfinals']:>5.1%} {r['round_of_16']:>5.1%} {r['group_advance']:>5.1%}")

    print(f"\n[OK] Predictions saved to {pred_path}")


def main():
    parser = argparse.ArgumentParser(description="World Cup 2026 Predictor")
    parser.add_argument("--steps", default="all", help="Comma-separated steps: fetch,features,train,simulate,all")
    parser.add_argument("--n-sims", type=int, default=10000, help="Number of Monte Carlo simulations")
    args = parser.parse_args()

    steps = args.steps.split(",")

    if "all" in steps:
        steps = ["fetch", "features", "train", "simulate"]

    if "fetch" in steps:
        step_fetch_data()
    if "features" in steps:
        step_build_features()
    if "train" in steps:
        step_train_model()
    if "simulate" in steps:
        step_simulate(n_sims=args.n_sims)


if __name__ == "__main__":
    main()
