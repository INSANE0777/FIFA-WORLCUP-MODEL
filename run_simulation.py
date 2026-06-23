"""
Run the World Cup 2026 Monte Carlo simulation using the trained XGBoost model.
"""
import os
import sys
import json
import pickle
import time
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.xgb_model import predict_match, FEATURE_COLS
from src.engine.tournament import WorldCupSimulator, load_groups

RAW_DIR = os.path.join(os.path.dirname(__file__), "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "data", "models")
PREDICTIONS_DIR = os.path.join(os.path.dirname(__file__), "data", "predictions")


def main():
    n_sims = 10000

    # Load models
    print("Loading trained models...")
    models = {}
    for name in ["outcome_model", "goals_home_model", "goals_away_model"]:
        path = os.path.join(MODELS_DIR, f"{name}.pkl")
        with open(path, "rb") as f:
            models[name] = pickle.load(f)
    print("[OK] Models loaded")

    # Load processed data
    elo_df = pd.read_csv(os.path.join(PROCESSED_DIR, "elo_ratings.csv"))
    elo_dict = dict(zip(elo_df["team"], elo_df["elo"]))
    print(f"[OK] ELO ratings loaded for {len(elo_dict)} teams")

    # Load FIFA rankings (latest per team)
    fifa_path = os.path.join(RAW_DIR, "fifa_rankings.csv")
    fifa_dict = {}
    if os.path.exists(fifa_path):
        fifa_df = pd.read_csv(fifa_path, parse_dates=["rank_date"])
        latest = fifa_df.sort_values("rank_date").groupby("country_full").last().reset_index()
        for _, row in latest.iterrows():
            fifa_dict[row["country_full"]] = int(row["rank"])
        print(f"[OK] FIFA rankings loaded for {len(fifa_dict)} teams")

    # Load player strength (if available)
    ps_path = os.path.join(PROCESSED_DIR, "player_strength.csv")
    ps_dict = {}
    if os.path.exists(ps_path):
        ps_df = pd.read_csv(ps_path)
        for _, row in ps_df.iterrows():
            ps_dict[row["team"]] = row.to_dict()
        print(f"[OK] Player strength loaded for {len(ps_dict)} teams")
    else:
        print("[!] No player strength data — using defaults (70 rating)")

    # Load results for form computation
    results = pd.read_csv(os.path.join(RAW_DIR, "international_results.csv"), parse_dates=["date"])
    results = results.dropna(subset=["home_score", "away_score"])
    print(f"[OK] International results loaded: {len(results):,} matches")

    # Pre-compute form for each WC team (last 10 matches)
    form_cache = {}
    def get_form(team):
        if team in form_cache:
            return form_cache[team]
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

    # FIFA rank with name variants
    name_variants = {
        "United States": ["United States", "USA"],
        "Turkey": ["Turkey"],
        "Czech Republic": ["Czech Republic", "Czechia"],
        "Ivory Coast": ["Cote d'Ivoire", "Ivory Coast"],
        "South Korea": ["Korea Republic", "South Korea"],
        "Iran": ["IR Iran", "Iran"],
        "Cape Verde": ["Cape Verde", "Cabo Verde"],
        "DR Congo": ["DR Congo", "Congo DR"],
        "Curacao": ["Curacao", "Curacao"],
        "Bosnia and Herzegovina": ["Bosnia and Herzegovina"],
        "Saudi Arabia": ["Saudi Arabia"],
        "New Zealand": ["New Zealand"],
    }
    def get_fifa_rank(team):
        for v in name_variants.get(team, [team]):
            if v in fifa_dict:
                return fifa_dict[v]
        return 100

    # Team name normalization for ELO lookup
    elo_name_map = {
        "USA": "United States",
        "Türkiye": "Turkey",
        "Czechia": "Czech Republic",
        "Côte d'Ivoire": "Ivory Coast",
        "Cabo Verde": "Cape Verde",
        "Congo DR": "DR Congo",
        "Curaçao": "Curacao",
        "Korea Republic": "South Korea",
    }

    def get_elo(team):
        if team in elo_dict:
            return elo_dict[team]
        mapped = elo_name_map.get(team, team)
        return elo_dict.get(mapped, 1500)

    # Build prediction function
    def predict_fn(home, away):
        home_elo = get_elo(home)
        away_elo = get_elo(away)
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
        return predict_match(models["outcome_model"], models["goals_home_model"], models["goals_away_model"], feats)

    # Run simulation
    groups = load_groups()

    # Pre-compute predictions for all unique team pairings
    all_teams = set()
    for teams in groups.values():
        all_teams.update(teams)
    all_teams = sorted(all_teams)
    print(f"\nPre-computing predictions for {len(all_teams)} teams ({len(all_teams)*(len(all_teams)-1)//2} pairings)...")

    prediction_cache = {}
    for i, home in enumerate(all_teams):
        for away in all_teams:
            if home == away:
                continue
            pred = predict_fn(home, away)
            prediction_cache[(home, away)] = pred
    print(f"[OK] {len(prediction_cache)} predictions cached")

    # Use cached predictions in simulation
    def cached_predict_fn(home, away):
        return prediction_cache.get((home, away), {"home_win_prob": 0.4, "draw_prob": 0.3, "away_win_prob": 0.3, "expected_home_goals": 1.5, "expected_away_goals": 1.2})

    sim = WorldCupSimulator(groups, cached_predict_fn)

    print(f"\nRunning {n_sims:,} Monte Carlo simulations...")
    t0 = time.time()
    stats = sim.run_monte_carlo(n_simulations=n_sims)
    elapsed = time.time() - t0
    print(f"Simulation completed in {elapsed:.1f}s ({n_sims/elapsed:.0f} sims/sec)")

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
    print(f"\n{'='*80}")
    print(f"  World Cup 2026 -- Win Probabilities ({n_sims:,} simulations)")
    print(f"{'='*80}")
    print(f"{'Rank':>4s}  {'Team':30s} {'Win':>7s} {'Final':>7s} {'Semi':>7s} {'QF':>7s} {'R16':>7s} {'Group':>7s}")
    print("-" * 80)
    for i, r in enumerate(results_list[:30], 1):
        print(f"{i:>4d}  {r['team']:30s} {r['winner']:>6.1%} {r['final']:>6.1%} {r['semifinals']:>6.1%} {r['quarterfinals']:>6.1%} {r['round_of_16']:>6.1%} {r['group_advance']:>6.1%}")

    print(f"\n[OK] Predictions saved to:")
    print(f"  JSON: {pred_path}")
    print(f"  CSV:  {csv_path}")


if __name__ == "__main__":
    main()
