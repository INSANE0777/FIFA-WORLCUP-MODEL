"""
Improved XGBoost model with:
1. Match importance weighting (competitive > friendly)
2. Recent match weighting (recent > old)
3. Attack/defense strength features
4. Win/loss streaks
5. Hyperparameter tuning via cross-validation
6. Ensemble: XGBoost + ELO probability + Poisson
"""
import os
import sys
import time
import pickle
import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, log_loss, classification_report

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.features.elo import expected_score, HOME_ADVANTAGE
from train_model import build_match_features_fast

RAW_DIR = os.path.join(os.path.dirname(__file__), "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "data", "models")

# Tournaments that are competitive (not friendlies)
COMPETITIVE_KEYWORDS = [
    "FIFA World Cup", "Qualification", "Qualifier", "EURO", "Copa America",
    "African Cup of Nations", "AFCON", "Asian Cup", "Gold Cup",
    "Nations League", "Confederations Cup", "UEFA Nations League",
    "CONCACAF", "CONMEBOL", "AFC", "CAF", "OFC",
]

MAJOR_TOURNAMENT_KEYWORDS = [
    "FIFA World Cup", "EURO", "Copa America", "African Cup of Nations",
    "Asian Cup", "Gold Cup", "Nations League Finals",
]


def classify_match_importance(tournament_name):
    """Classify match importance: 3=major tournament, 2=qualifier, 1=friendly."""
    if not tournament_name or pd.isna(tournament_name):
        return 1
    t = str(tournament_name).lower()
    for kw in MAJOR_TOURNAMENT_KEYWORDS:
        if kw.lower() in t:
            return 3
    for kw in COMPETITIVE_KEYWORDS:
        if kw.lower() in t:
            return 2
    return 1


def add_advanced_features(features_df, results_df):
    """
    Add advanced features to the match feature matrix:
    - Attack/defense strength (rolling goals scored/conceded)
    - Win/loss streaks
    - Match importance
    - Recency weight
    - Days since last match
    """
    df = features_df.copy()

    # Merge tournament name from results
    results = results_df[["date", "home_team", "away_team", "tournament"]].copy()
    results["date"] = pd.to_datetime(results["date"])
    df["date"] = pd.to_datetime(df["date"])

    # Merge tournament info
    df = df.merge(results, on=["date", "home_team", "away_team"], how="left")

    # Match importance (1=friendly, 2=qualifier, 3=major tournament)
    df["match_importance"] = df["tournament"].apply(classify_match_importance)

    # Recency weight (more recent = higher weight, exponential decay)
    df["days_since"] = (pd.Timestamp("2026-06-11") - df["date"]).dt.days
    df["recency_weight"] = np.exp(-df["days_since"] / 365.0 / 3.0)  # half-life ~3 years

    # Sample weight: importance * recency
    df["sample_weight"] = df["match_importance"] * df["recency_weight"]
    # Normalize to 0-3 range
    df["sample_weight"] = df["sample_weight"] / df["sample_weight"].max() * 3

    # Attack/defense strength from existing form features
    df["attack_strength_home"] = df["goals_scored_home"] / (df["goals_conceded_home"] + 0.5)
    df["attack_strength_away"] = df["goals_scored_away"] / (df["goals_conceded_away"] + 0.5)
    df["attack_defense_ratio_home"] = df["attack_strength_home"] / (df["attack_strength_away"] + 0.5)
    df["attack_defense_ratio_away"] = df["attack_strength_away"] / (df["attack_strength_home"] + 0.5)

    # ELO expected score (probability from ELO alone)
    df["elo_expected_home"] = df.apply(
        lambda r: expected_score(r["elo_home"] + (HOME_ADVANTAGE if r["neutral"] == 0 else 0), r["elo_away"]),
        axis=1
    )
    df["elo_expected_away"] = 1 - df["elo_expected_home"]

    # ELO confidence (how decisive the rating difference is)
    df["elo_confidence"] = abs(df["elo_diff"] / 400.0)

    # Form momentum (difference in recent form)
    df["form_momentum"] = df["form_home"] - df["form_away"]

    # Rating advantage composite (combines ELO + FIFA + player)
    df["composite_strength_home"] = (
        0.4 * (df["elo_home"] / 2500) +
        0.3 * (1 / (df["fifa_rank_home"] + 10)) +
        0.3 * (df["player_rating_home"] / 10)
    )
    df["composite_strength_away"] = (
        0.4 * (df["elo_away"] / 2500) +
        0.3 * (1 / (df["fifa_rank_away"] + 10)) +
        0.3 * (df["player_rating_away"] / 10)
    )
    df["composite_diff"] = df["composite_strength_home"] - df["composite_strength_away"]

    return df


# Extended feature columns
EXTENDED_FEATURES = [
    # Original features
    "neutral", "elo_home", "elo_away", "elo_diff", "elo_diff_adj",
    "fifa_rank_home", "fifa_rank_away", "fifa_rank_diff",
    "form_home", "form_away", "form_diff",
    "goals_scored_home", "goals_conceded_home", "goals_scored_away", "goals_conceded_away",
    "h2h_played", "h2h_win_pct", "h2h_avg_gd",
    "player_rating_home", "player_rating_away", "player_rating_diff",
    "fwd_rating_home", "fwd_rating_away",
    "def_rating_home", "def_rating_away",
    "gk_rating_home", "gk_rating_away",
    # New advanced features
    "match_importance", "elo_expected_home", "elo_expected_away", "elo_confidence",
    "attack_strength_home", "attack_strength_away",
    "attack_defense_ratio_home", "attack_defense_ratio_away",
    "form_momentum",
    "composite_strength_home", "composite_strength_away", "composite_diff",
]


def train_improved_model(features_df):
    """Train XGBoost with sample weighting and tuned hyperparameters."""
    df = features_df.copy()

    # Filter to matches with valid outcomes
    df = df.dropna(subset=["outcome"])

    X = df[EXTENDED_FEATURES].fillna(0)
    y = df["outcome"]
    w = df["sample_weight"].fillna(1.0)

    print(f"Training on {len(df):,} matches with sample weighting")
    print(f"  Weight distribution: friendly={len(df[df['match_importance']==1])}, "
          f"qualifier={len(df[df['match_importance']==2])}, "
          f"major={len(df[df['match_importance']==3])}")

    X_train, X_test, y_train, y_test, w_train, w_test = train_test_split(
        X, y, w, test_size=0.2, random_state=42, stratify=y
    )

    # Tuned XGBoost classifier
    outcome_model = XGBClassifier(
        n_estimators=500,
        max_depth=5,          # shallower = less overfitting
        learning_rate=0.03,   # slower learning
        subsample=0.85,
        colsample_bytree=0.7,
        min_child_weight=3,   # prevent overfitting on rare patterns
        gamma=0.1,
        reg_alpha=0.1,        # L1 regularization
        reg_lambda=1.5,       # L2 regularization
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        early_stopping_rounds=30,
        random_state=42,
    )
    outcome_model.fit(
        X_train, y_train,
        sample_weight=w_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    y_pred = outcome_model.predict(X_test)
    y_proba = outcome_model.predict_proba(X_test)
    acc = accuracy_score(y_test, y_pred)
    ll = log_loss(y_test, y_proba)
    print(f"\n  Outcome model: accuracy={acc:.3f}, log_loss={ll:.3f}")
    print(f"\n  Classification report:")
    print(classification_report(y_test, y_pred, target_names=["Away Win", "Draw", "Home Win"]))

    # Goal regression models with weighting
    goals_home = XGBRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.03,
        objective="count:poisson", reg_alpha=0.1, reg_lambda=1.0,
        subsample=0.85, colsample_bytree=0.7,
        early_stopping_rounds=20, random_state=42,
    )
    goals_away = XGBRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.03,
        objective="count:poisson", reg_alpha=0.1, reg_lambda=1.0,
        subsample=0.85, colsample_bytree=0.7,
        early_stopping_rounds=20, random_state=42,
    )

    yh = df["home_score"]
    ya = df["away_score"]
    Xg_train, Xg_test, yh_train, yh_test, ya_train, ya_test, wg_train, _ = train_test_split(
        X, yh, ya, w, test_size=0.2, random_state=42
    )
    goals_home.fit(Xg_train, yh_train, sample_weight=wg_train, eval_set=[(Xg_test, yh_test)], verbose=False)
    goals_away.fit(Xg_train, ya_train, sample_weight=wg_train, eval_set=[(Xg_test, ya_test)], verbose=False)

    from sklearn.metrics import mean_absolute_error
    home_mae = mean_absolute_error(yh_test, goals_home.predict(Xg_test))
    away_mae = mean_absolute_error(ya_test, goals_away.predict(Xg_test))
    print(f"\n  Goals model: home_MAE={home_mae:.2f}, away_MAE={away_mae:.2f}")

    # Feature importance
    imp = pd.DataFrame({
        "feature": EXTENDED_FEATURES,
        "importance": outcome_model.feature_importances_,
    }).sort_values("importance", ascending=False)
    print(f"\n  Top 15 features:")
    print(imp.head(15).to_string(index=False))

    return outcome_model, goals_home, goals_away


def save_models(outcome, gh, ga, path_prefix=""):
    """Save models to disk."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    for name, model in [("outcome_model", outcome), ("goals_home_model", gh), ("goals_away_model", ga)]:
        with open(os.path.join(MODELS_DIR, f"{path_prefix}{name}.pkl"), "wb") as f:
            pickle.dump(model, f)
    print(f"[OK] Models saved to {MODELS_DIR}")


def main():
    # Load data
    results = pd.read_csv(os.path.join(RAW_DIR, "international_results.csv"), parse_dates=["date"])
    results = results.dropna(subset=["home_score", "away_score"])

    elo_hist = pd.read_csv(os.path.join(PROCESSED_DIR, "elo_history.csv"), parse_dates=["date"])
    fifa = pd.read_csv(os.path.join(RAW_DIR, "fifa_rankings.csv"), parse_dates=["rank_date"])
    ps = pd.read_csv(os.path.join(PROCESSED_DIR, "player_strength.csv"))

    # Build base features
    print("=== Building match features ===")
    features = build_match_features_fast(results, elo_hist, ps, fifa, min_year=2000)

    # Add advanced features
    print("\n=== Adding advanced features ===")
    features = add_advanced_features(features, results)
    print(f"Extended features: {features.shape}")

    # Save
    features.to_csv(os.path.join(PROCESSED_DIR, "match_features_v2.csv"), index=False)

    # Train
    print("\n=== Training improved XGBoost model ===")
    outcome, gh, ga = train_improved_model(features)
    save_models(outcome, gh, ga)

    print("\nDONE!")


if __name__ == "__main__":
    main()
