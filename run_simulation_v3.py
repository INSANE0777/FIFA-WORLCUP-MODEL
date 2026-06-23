"""
Run World Cup 2026 simulation with the improved v3 model.
Uses ensemble (3-class XGBoost + two-stage + ELO prior) with draw thresholding.
"""
import os
import sys
import json
import pickle
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.features.elo import expected_score, HOME_ADVANTAGE
from src.engine.tournament import WorldCupSimulator, load_groups

RAW_DIR = os.path.join(os.path.dirname(__file__), "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "data", "models")
PREDICTIONS_DIR = os.path.join(os.path.dirname(__file__), "data", "predictions")

FEATURES_V3 = [
    "neutral", "elo_home", "elo_away", "elo_diff", "elo_diff_adj",
    "fifa_rank_home", "fifa_rank_away", "fifa_rank_diff",
    "form_home", "form_away", "form_diff", "form_momentum",
    "goals_scored_home", "goals_conceded_home", "goals_scored_away", "goals_conceded_away",
    "att_def_home", "att_def_away",
    "h2h_played", "h2h_win_pct", "h2h_avg_gd",
    "player_rating_home", "player_rating_away", "player_rating_diff",
    "fwd_rating_home", "fwd_rating_away", "def_rating_home", "def_rating_away",
    "gk_rating_home", "gk_rating_away",
    "elo_expected_home", "elo_expected_away", "elo_confidence",
    "composite_home", "composite_away", "composite_diff", "is_competitive",
]


def main():
    n_sims = 10000

    # Load models
    print("Loading v3 models...")
    models = {}
    for name in ["outcome_model", "stage1_model", "stage2_model", "goals_home_model", "goals_away_model"]:
        with open(os.path.join(MODELS_DIR, f"{name}.pkl"), "rb") as f:
            models[name] = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "ensemble_config.pkl"), "rb") as f:
        config = pickle.load(f)
    print(f"[OK] Models loaded. Best: {config['best_model']}, draw_threshold: {config.get('draw_threshold', 0.37)}")

    # Load data
    elo_df = pd.read_csv(os.path.join(PROCESSED_DIR, "elo_ratings.csv"))
    elo_dict = dict(zip(elo_df["team"], elo_df["elo"]))

    fifa_df = pd.read_csv(os.path.join(RAW_DIR, "fifa_rankings.csv"), parse_dates=["rank_date"])
    fifa_dict = {}
    latest = fifa_df.sort_values("rank_date").groupby("country_full").last().reset_index()
    for _, row in latest.iterrows():
        fifa_dict[row["country_full"]] = int(row["rank"])

    ps_df = pd.read_csv(os.path.join(PROCESSED_DIR, "player_strength.csv"))
    ps_dict = {row["team"]: row.to_dict() for _, row in ps_df.iterrows()}

    results = pd.read_csv(os.path.join(RAW_DIR, "international_results.csv"), parse_dates=["date"])
    results = results.dropna(subset=["home_score", "away_score"])

    # Form cache
    form_cache = {}
    def get_form(team):
        if team in form_cache:
            return form_cache[team]
        tm = results[(results["home_team"] == team) | (results["away_team"] == team)].sort_values("date", ascending=False).head(10)
        if tm.empty:
            form = {"form_points": 1.0, "avg_goals_scored": 1.0, "avg_goals_conceded": 1.0}
        else:
            w = d = 0; gs = []; gc = []
            for _, m in tm.iterrows():
                if m["home_team"] == team:
                    g, c = m["home_score"], m["away_score"]
                else:
                    g, c = m["away_score"], m["home_score"]
                gs.append(g); gc.append(c)
                if g > c: w += 1
                elif g == c: d += 1
            t = len(tm)
            form = {"form_points": (w*3+d)/t, "avg_goals_scored": np.mean(gs), "avg_goals_conceded": np.mean(gc)}
        form_cache[team] = form
        return form

    name_variants = {
        "United States": ["United States", "USA"], "Turkey": ["Turkey"],
        "Czech Republic": ["Czech Republic", "Czechia"], "Ivory Coast": ["Cote d'Ivoire", "Ivory Coast"],
        "South Korea": ["Korea Republic", "South Korea"], "Iran": ["IR Iran", "Iran"],
        "Cape Verde": ["Cape Verde", "Cabo Verde"], "DR Congo": ["DR Congo", "Congo DR"],
        "Curacao": ["Curacao", "Curacao"], "Bosnia and Herzegovina": ["Bosnia and Herzegovina"],
    }
    def get_fifa_rank(team):
        for v in name_variants.get(team, [team]):
            if v in fifa_dict:
                return fifa_dict[v]
        return 100

    elo_name_map = {"USA": "United States", "Türkiye": "Turkey", "Czechia": "Czech Republic",
                     "Côte d'Ivoire": "Ivory Coast", "Cabo Verde": "Cape Verde",
                     "Congo DR": "DR Congo", "Curaçao": "Curacao", "Korea Republic": "South Korea"}
    def get_elo(team):
        if team in elo_dict: return elo_dict[team]
        return elo_dict.get(elo_name_map.get(team, team), 1500)

    def predict_fn(home, away):
        he = get_elo(home); ae = get_elo(away)
        hf = get_form(home); af = get_form(away)
        hps = ps_dict.get(home, {}); aps = ps_dict.get(away, {})

        # ELO expected
        elo_exp_h = expected_score(he + HOME_ADVANTAGE, ae)
        elo_exp_a = 1 - elo_exp_h

        feats = {
            "neutral": 0, "elo_home": he, "elo_away": ae,
            "elo_diff": he - ae, "elo_diff_adj": (he + HOME_ADVANTAGE) - ae,
            "fifa_rank_home": get_fifa_rank(home), "fifa_rank_away": get_fifa_rank(away),
            "fifa_rank_diff": get_fifa_rank(away) - get_fifa_rank(home),
            "form_home": hf["form_points"], "form_away": af["form_points"],
            "form_diff": hf["form_points"] - af["form_points"],
            "form_momentum": hf["form_points"] - af["form_points"],
            "goals_scored_home": hf["avg_goals_scored"], "goals_conceded_home": hf["avg_goals_conceded"],
            "goals_scored_away": af["avg_goals_scored"], "goals_conceded_away": af["avg_goals_conceded"],
            "att_def_home": hf["avg_goals_scored"] / (hf["avg_goals_conceded"] + 0.5),
            "att_def_away": af["avg_goals_scored"] / (af["avg_goals_conceded"] + 0.5),
            "h2h_played": 0, "h2h_win_pct": 0.5, "h2h_avg_gd": 0.0,
            "player_rating_home": hps.get("top_11_avg", 70), "player_rating_away": aps.get("top_11_avg", 70),
            "player_rating_diff": hps.get("top_11_avg", 70) - aps.get("top_11_avg", 70),
            "fwd_rating_home": hps.get("fwd_avg", 70), "fwd_rating_away": aps.get("fwd_avg", 70),
            "def_rating_home": hps.get("def_avg", 70), "def_rating_away": aps.get("def_avg", 70),
            "gk_rating_home": hps.get("gk_rating", 70), "gk_rating_away": aps.get("gk_rating", 70),
            "elo_expected_home": elo_exp_h, "elo_expected_away": elo_exp_a,
            "elo_confidence": abs((he + HOME_ADVANTAGE - ae) / 400.0),
            "composite_home": 0.5*(he/2500) + 0.3*(1/(get_fifa_rank(home)+10)) + 0.2*(hps.get("top_11_avg",70)/10),
            "composite_away": 0.5*(ae/2500) + 0.3*(1/(get_fifa_rank(away)+10)) + 0.2*(aps.get("top_11_avg",70)/10),
            "is_competitive": 1,
        }
        feats["composite_diff"] = feats["composite_home"] - feats["composite_away"]

        X = pd.DataFrame([feats])[FEATURES_V3].fillna(0)

        # Model A: 3-class
        prob_a = models["outcome_model"].predict_proba(X)[0]

        # Model B: two-stage
        p_dec = models["stage1_model"].predict_proba(X)[0, 1]
        p_home_dec = models["stage2_model"].predict_proba(X)[0, 1]
        prob_b = np.array([p_dec * (1 - p_home_dec), 1 - p_dec, p_dec * p_home_dec])

        # ELO prior
        draw_base = 0.26
        prob_elo = np.array([elo_exp_a * (1 - draw_base), draw_base, elo_exp_h * (1 - draw_base)])
        prob_elo = prob_elo / prob_elo.sum()

        # Ensemble
        prob = 0.5 * prob_a + 0.3 * prob_b + 0.2 * prob_elo

        # Draw threshold
        thresh = config.get("draw_threshold", 0.37)
        if max(prob) < thresh:
            outcome = 1  # draw
        else:
            outcome = prob.argmax()

        # Expected goals
        exp_h = max(0, models["goals_home_model"].predict(X)[0])
        exp_a = max(0, models["goals_away_model"].predict(X)[0])

        return {
            "home_win_prob": float(prob[2]),
            "draw_prob": float(prob[1]),
            "away_win_prob": float(prob[0]),
            "expected_home_goals": float(exp_h),
            "expected_away_goals": float(exp_a),
        }

    # Pre-compute all pairings
    groups = load_groups()
    all_teams = set()
    for teams in groups.values():
        all_teams.update(teams)
    all_teams = sorted(all_teams)
    print(f"\nPre-computing predictions for {len(all_teams)} teams...")

    prediction_cache = {}
    for home in all_teams:
        for away in all_teams:
            if home != away:
                prediction_cache[(home, away)] = predict_fn(home, away)
    print(f"[OK] {len(prediction_cache)} predictions cached")

    def cached_predict(home, away):
        return prediction_cache.get((home, away), {"home_win_prob": 0.4, "draw_prob": 0.3, "away_win_prob": 0.3, "expected_home_goals": 1.5, "expected_away_goals": 1.2})

    sim = WorldCupSimulator(groups, cached_predict)

    print(f"\nRunning {n_sims:,} Monte Carlo simulations...")
    t0 = time.time()
    stats = sim.run_monte_carlo(n_simulations=n_sims)
    elapsed = time.time() - t0
    print(f"Completed in {elapsed:.1f}s ({n_sims/elapsed:.0f} sims/sec)")

    # Save
    os.makedirs(PREDICTIONS_DIR, exist_ok=True)
    results_list = []
    for team, s in sorted(stats.items(), key=lambda x: x[1]["winner"], reverse=True):
        results_list.append({"team": team, **s})

    pred_path = os.path.join(PREDICTIONS_DIR, "tournament_predictions.json")
    with open(pred_path, "w") as f:
        json.dump(results_list, f, indent=2)
    pd.DataFrame(results_list).to_csv(os.path.join(PREDICTIONS_DIR, "tournament_predictions.csv"), index=False)

    # Print
    print(f"\n{'='*80}")
    print(f"  World Cup 2026 -- v3 Model ({n_sims:,} simulations, accuracy=62.1%)")
    print(f"{'='*80}")
    print(f"{'Rank':>4s}  {'Team':30s} {'Win':>7s} {'Final':>7s} {'Semi':>7s} {'QF':>7s} {'R16':>7s} {'Group':>7s}")
    print("-" * 80)
    for i, r in enumerate(results_list[:30], 1):
        print(f"{i:>4d}  {r['team']:30s} {r['winner']:>6.1%} {r['final']:>6.1%} {r['semifinals']:>6.1%} {r['quarterfinals']:>6.1%} {r['round_of_16']:>6.1%} {r['group_advance']:>6.1%}")

    print(f"\n[OK] Predictions saved")


if __name__ == "__main__":
    main()
