"""
XGBoost prediction model for football match outcomes.
Features: ELO diff, FIFA rank diff, form diff, player rating diff, H2H, etc.
Target: Match outcome (home_win, draw, away_win) as classification
        + goal prediction as regression.
"""
import os
import pandas as pd
import numpy as np
import pickle
from xgboost import XGBClassifier, XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, log_loss, mean_absolute_error

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "models")


def build_match_features(results_df, elo_history, player_strength_df=None, fifa_rankings_df=None):
    """
    Build feature matrix for all historical matches.
    Each row = one match with engineered features.
    """
    df = results_df.sort_values("date").copy()
    features_list = []

    # Pre-compute ELO history lookup
    elo_history_sorted = elo_history.sort_values(["team", "date"])

    # Pre-compute team form cache
    form_cache = {}

    for idx, row in df.iterrows():
        home = row["home_team"]
        away = row["away_team"]
        date = row["date"]
        neutral = row.get("neutral", False)

        # Get ELO ratings as of this match date
        home_elo = _get_latest_elo(elo_history_sorted, home, date)
        away_elo = _get_latest_elo(elo_history_sorted, away, date)

        # FIFA ranking (if available)
        home_rank = _get_latest_fifa_rank(fifa_rankings_df, home, date) if fifa_rankings_df is not None else None
        away_rank = _get_latest_fifa_rank(fifa_rankings_df, away, date) if fifa_rankings_df is not None else None

        # Recent form (last 10 matches before this date)
        home_form = _get_cached_form(results_df, home, date, form_cache)
        away_form = _get_cached_form(results_df, away, date, form_cache)

        # H2H
        h2h = _compute_h2h_up_to(results_df, home, away, date)

        # Player strength (if available — static per team)
        home_ps = _get_player_strength(player_strength_df, home) if player_strength_df is not None else {}
        away_ps = _get_player_strength(player_strength_df, away) if player_strength_df is not None else {}

        features = {
            "date": date,
            "home_team": home,
            "away_team": away,
            "neutral": int(neutral),
            # ELO features
            "elo_home": home_elo,
            "elo_away": away_elo,
            "elo_diff": home_elo - away_elo,
            "elo_diff_adj": (home_elo + 65) - away_elo if not neutral else home_elo - away_elo,
            # FIFA rank features
            "fifa_rank_home": home_rank if home_rank else 100,
            "fifa_rank_away": away_rank if away_rank else 100,
            "fifa_rank_diff": (away_rank if away_rank else 100) - (home_rank if home_rank else 100),
            # Form features
            "form_home": home_form.get("form_points", 1.0),
            "form_away": away_form.get("form_points", 1.0),
            "form_diff": home_form.get("form_points", 1.0) - away_form.get("form_points", 1.0),
            "goals_scored_home": home_form.get("avg_goals_scored", 1.0),
            "goals_conceded_home": home_form.get("avg_goals_conceded", 1.0),
            "goals_scored_away": away_form.get("avg_goals_scored", 1.0),
            "goals_conceded_away": away_form.get("avg_goals_conceded", 1.0),
            # H2H features
            "h2h_played": h2h.get("h2h_played", 0),
            "h2h_win_pct": h2h.get("h2h_win_pct", 0.5),
            "h2h_avg_gd": h2h.get("h2h_avg_goal_diff", 0.0),
            # Player strength features
            "player_rating_home": home_ps.get("top_11_avg", 70),
            "player_rating_away": away_ps.get("top_11_avg", 70),
            "player_rating_diff": home_ps.get("top_11_avg", 70) - away_ps.get("top_11_avg", 70),
            "fwd_rating_home": home_ps.get("fwd_avg", 70),
            "fwd_rating_away": away_ps.get("fwd_avg", 70),
            "def_rating_home": home_ps.get("def_avg", 70),
            "def_rating_away": away_ps.get("def_avg", 70),
            "gk_rating_home": home_ps.get("gk_rating", 70),
            "gk_rating_away": away_ps.get("gk_rating", 70),
            # Target
            "home_score": row["home_score"],
            "away_score": row["away_score"],
            "goal_diff": row["home_score"] - row["away_score"],
            "total_goals": row["home_score"] + row["away_score"],
            # Outcome: 0=away win, 1=draw, 2=home win
            "outcome": 2 if row["home_score"] > row["away_score"] else (1 if row["home_score"] == row["away_score"] else 0),
        }
        features_list.append(features)

    return pd.DataFrame(features_list)


def _get_latest_elo(elo_history, team, date):
    """Get ELO rating for a team as of a given date."""
    team_hist = elo_history[elo_history["team"] == team]
    team_hist = team_hist[team_hist["date"] < date]
    if team_hist.empty:
        return 1500.0
    return float(team_hist.iloc[-1]["elo"])


def _get_latest_fifa_rank(rankings_df, team, date):
    """Get FIFA ranking for a team as of a given date."""
    if rankings_df is None:
        return None
    # Handle name variants
    name_variants = _get_name_variants(team)
    mask = rankings_df["country_full"].isin(name_variants) & (rankings_df["rank_date"] <= date)
    filtered = rankings_df[mask].sort_values("rank_date")
    if filtered.empty:
        return None
    return int(filtered.iloc[-1]["rank"])


def _get_name_variants(team):
    """Return possible name variants for a team in the FIFA rankings."""
    variants = {team}
    variants_map = {
        "USA": {"United States", "USA"},
        "United States": {"United States", "USA"},
        "Türkiye": {"Turkey", "Türkiye"},
        "Turkey": {"Turkey", "Türkiye"},
        "Czech Republic": {"Czech Republic", "Czechia"},
        "Czechia": {"Czech Republic", "Czechia"},
        "Ivory Coast": {"Côte d'Ivoire", "Ivory Coast"},
        "Côte d'Ivoire": {"Côte d'Ivoire", "Ivory Coast"},
        "South Korea": {"Korea Republic", "South Korea"},
        "Korea Republic": {"Korea Republic", "South Korea"},
        "IR Iran": {"IR Iran", "Iran"},
        "Iran": {"IR Iran", "Iran"},
        "Cape Verde": {"Cape Verde", "Cabo Verde"},
        "Cabo Verde": {"Cape Verde", "Cabo Verde"},
        "DR Congo": {"DR Congo", "Congo DR", "Congo"},
        "Curaçao": {"Curaçao", "Curacao"},
        "Curacao": {"Curaçao", "Curacao"},
        "Bosnia and Herzegovina": {"Bosnia and Herzegovina", "Bosnia"},
    }
    return variants_map.get(team, variants)


def _get_cached_form(results_df, team, date, cache):
    """Compute or retrieve cached form for a team at a given date."""
    cache_key = (team, date.strftime("%Y-%m-%d"))
    if cache_key in cache:
        return cache[cache_key]

    df = results_df[results_df["date"] < date]
    team_matches = df[(df["home_team"] == team) | (df["away_team"] == team)].sort_values("date", ascending=False).head(10)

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
            if gs > gc:
                wins += 1
            elif gs == gc:
                draws += 1
        total = len(team_matches)
        form = {
            "form_points": (wins * 3 + draws) / total,
            "avg_goals_scored": np.mean(gs_list),
            "avg_goals_conceded": np.mean(gc_list),
        }

    cache[cache_key] = form
    return form


def _compute_h2h_up_to(results_df, team_a, team_b, date):
    """Compute H2H record up to a given date."""
    df = results_df[results_df["date"] < date]
    h2h = df[
        ((df["home_team"] == team_a) & (df["away_team"] == team_b)) |
        ((df["home_team"] == team_b) & (df["away_team"] == team_a))
    ]
    if h2h.empty:
        return {"h2h_played": 0, "h2h_win_pct": 0.5, "h2h_avg_goal_diff": 0.0}

    wins = draws = 0
    gds = []
    for _, m in h2h.iterrows():
        if m["home_team"] == team_a:
            gd = m["home_score"] - m["away_score"]
        else:
            gd = m["away_score"] - m["home_score"]
        gds.append(gd)
        if gd > 0:
            wins += 1
        elif gd == 0:
            draws += 1

    total = len(h2h)
    return {
        "h2h_played": total,
        "h2h_win_pct": wins / total,
        "h2h_avg_goal_diff": np.mean(gds),
    }


def _get_player_strength(ps_df, team):
    """Get player strength dict for a team."""
    if ps_df is None or ps_df.empty:
        return {}
    row = ps_df[ps_df["team"] == team]
    if row.empty:
        return {}
    return row.iloc[0].to_dict()


# === Model Training ===

FEATURE_COLS = [
    "neutral", "elo_home", "elo_away", "elo_diff", "elo_diff_adj",
    "fifa_rank_home", "fifa_rank_away", "fifa_rank_diff",
    "form_home", "form_away", "form_diff",
    "goals_scored_home", "goals_conceded_home", "goals_scored_away", "goals_conceded_away",
    "h2h_played", "h2h_win_pct", "h2h_avg_gd",
    "player_rating_home", "player_rating_away", "player_rating_diff",
    "fwd_rating_home", "fwd_rating_away",
    "def_rating_home", "def_rating_away",
    "gk_rating_home", "gk_rating_away",
]


def train_model(features_df, use_recent_only=True, min_year=2000):
    """
    Train XGBoost models for match outcome prediction.
    Returns: (outcome_model, goals_home_model, goals_away_model)
    """
    df = features_df.copy()
    df["year"] = pd.to_datetime(df["date"]).dt.year

    if use_recent_only:
        df = df[df["year"] >= min_year]

    print(f"Training on {len(df):,} matches (since {min_year})")

    X = df[FEATURE_COLS].fillna(0)
    y_outcome = df["outcome"]  # 0=away win, 1=draw, 2=home win
    y_home_goals = df["home_score"]
    y_away_goals = df["away_score"]

    X_train, X_test, y_train, y_test = train_test_split(X, y_outcome, test_size=0.2, random_state=42, stratify=y_outcome)

    # Outcome classifier
    outcome_model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=42,
    )
    outcome_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    y_pred = outcome_model.predict(X_test)
    y_proba = outcome_model.predict_proba(X_test)
    acc = accuracy_score(y_test, y_pred)
    ll = log_loss(y_test, y_proba)
    print(f"  Outcome model: accuracy={acc:.3f}, log_loss={ll:.3f}")

    # Goal regression models
    goals_home_model = XGBRegressor(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        objective="count:poisson", random_state=42,
    )
    goals_away_model = XGBRegressor(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        objective="count:poisson", random_state=42,
    )

    Xg_train, Xg_test, yh_train, yh_test, ya_train, ya_test = train_test_split(
        X, y_home_goals, y_away_goals, test_size=0.2, random_state=42
    )
    goals_home_model.fit(Xg_train, yh_train, eval_set=[(Xg_test, yh_test)], verbose=False)
    goals_away_model.fit(Xg_train, ya_train, eval_set=[(Xg_test, ya_test)], verbose=False)

    home_mae = mean_absolute_error(yh_test, goals_home_model.predict(Xg_test))
    away_mae = mean_absolute_error(ya_test, goals_away_model.predict(Xg_test))
    print(f"  Goals model: home_MAE={home_mae:.2f}, away_MAE={away_mae:.2f}")

    # Feature importance
    imp = pd.DataFrame({
        "feature": FEATURE_COLS,
        "importance": outcome_model.feature_importances_,
    }).sort_values("importance", ascending=False)
    print("\n  Top 10 features:")
    print(imp.head(10).to_string(index=False))

    return outcome_model, goals_home_model, goals_away_model


def save_models(outcome_model, goals_home_model, goals_away_model):
    """Save trained models to disk."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(os.path.join(MODELS_DIR, "outcome_model.pkl"), "wb") as f:
        pickle.dump(outcome_model, f)
    with open(os.path.join(MODELS_DIR, "goals_home_model.pkl"), "wb") as f:
        pickle.dump(goals_home_model, f)
    with open(os.path.join(MODELS_DIR, "goals_away_model.pkl"), "wb") as f:
        pickle.dump(goals_away_model, f)
    print(f"[OK] Models saved to {MODELS_DIR}")


def load_models():
    """Load trained models from disk."""
    models = {}
    for name in ["outcome_model", "goals_home_model", "goals_away_model"]:
        path = os.path.join(MODELS_DIR, f"{name}.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                models[name] = pickle.load(f)
        else:
            return None
    return models


def predict_match(outcome_model, goals_home_model, goals_away_model, features_dict):
    """
    Predict a single match outcome.
    Returns: {home_win_prob, draw_prob, away_win_prob, expected_home_goals, expected_away_goals}
    """
    X = pd.DataFrame([features_dict])[FEATURE_COLS].fillna(0)
    proba = outcome_model.predict_proba(X)[0]
    home_goals = max(0, goals_home_model.predict(X)[0])
    away_goals = max(0, goals_away_model.predict(X)[0])

    return {
        "home_win_prob": float(proba[2]),
        "draw_prob": float(proba[1]),
        "away_win_prob": float(proba[0]),
        "expected_home_goals": float(home_goals),
        "expected_away_goals": float(away_goals),
    }


if __name__ == "__main__":
    # Build features and train
    results_path = os.path.join(RAW_DIR, "international_results.csv")
    if not os.path.exists(results_path):
        print("ERROR: Run fetch_international_results.py first!")
        exit(1)

    from src.features.elo import compute_elo_history
    results = pd.read_csv(results_path, parse_dates=["date"])
    print("Computing ELO history...")
    elo_hist = compute_elo_history(results)

    # Try to load player strength
    ps_path = os.path.join(PROCESSED_DIR, "player_strength.csv")
    player_strength = pd.read_csv(ps_path) if os.path.exists(ps_path) else None

    # Try to load FIFA rankings
    fifa_path = os.path.join(RAW_DIR, "fifa_rankings.csv")
    fifa_rankings = pd.read_csv(fifa_path, parse_dates=["rank_date"]) if os.path.exists(fifa_path) else None

    print("Building match features (this may take a while)...")
    features = build_match_features(results, elo_hist, player_strength, fifa_rankings)
    features_path = os.path.join(PROCESSED_DIR, "match_features.csv")
    features.to_csv(features_path, index=False)
    print(f"[OK] Features saved to {features_path}")

    print("\nTraining models...")
    outcome, gh, ga = train_model(features)
    save_models(outcome, gh, ga)
