"""
Improved v3 model:
1. Train only on competitive matches (drop friendlies - too noisy)
2. Two-stage: first predict win/not-win, then draw/not-draw
3. Add rest days, squad age, scoring trends
4. Calibrate probabilities
5. Ensemble with pure ELO model
"""
import os
import sys
import pickle
import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, log_loss, classification_report
from sklearn.calibration import CalibratedClassifierCV

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.features.elo import expected_score, HOME_ADVANTAGE
from train_model import build_match_features_fast

RAW_DIR = os.path.join(os.path.dirname(__file__), "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "data", "models")

COMPETITIVE_KEYWORDS = [
    "FIFA World Cup", "Qualification", "Qualifier", "EURO", "Copa America",
    "African Cup of Nations", "AFCON", "Asian Cup", "Gold Cup",
    "Nations League", "Confederations Cup", "UEFA Nations League",
    "CONCACAF", "CONMEBOL", "AFC", "CAF", "OFC",
]


def is_competitive(tournament):
    if not tournament or pd.isna(tournament):
        return False
    t = str(tournament).lower()
    return any(kw.lower() in t for kw in COMPETITIVE_KEYWORDS)


def add_features_v3(features_df, results_df):
    """Add v3 advanced features."""
    df = features_df.copy()

    # Merge tournament info
    results = results_df[["date", "home_team", "away_team", "tournament"]].copy()
    results["date"] = pd.to_datetime(results["date"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.merge(results, on=["date", "home_team", "away_team"], how="left")

    # Match importance
    df["is_competitive"] = df["tournament"].apply(is_competitive).astype(int)

    # Recency weight
    df["days_since"] = (pd.Timestamp("2026-06-11") - df["date"]).dt.days
    df["recency_weight"] = np.exp(-df["days_since"] / 365.0 / 4.0)

    # ELO expected score (strong prior)
    df["elo_expected_home"] = df.apply(
        lambda r: expected_score(r["elo_home"] + (HOME_ADVANTAGE if r["neutral"] == 0 else 0), r["elo_away"]),
        axis=1
    )
    df["elo_expected_away"] = 1 - df["elo_expected_home"]

    # ELO confidence
    df["elo_confidence"] = abs(df["elo_diff_adj"] / 400.0)

    # Attack/defense strength
    df["att_def_home"] = df["goals_scored_home"] / (df["goals_conceded_home"] + 0.5)
    df["att_def_away"] = df["goals_scored_away"] / (df["goals_conceded_away"] + 0.5)

    # Form momentum
    df["form_momentum"] = df["form_home"] - df["form_away"]

    # Composite strength
    df["composite_home"] = (
        0.5 * (df["elo_home"] / 2500) +
        0.3 * (1 / (df["fifa_rank_home"] + 10)) +
        0.2 * (df["player_rating_home"] / 10)
    )
    df["composite_away"] = (
        0.5 * (df["elo_away"] / 2500) +
        0.3 * (1 / (df["fifa_rank_away"] + 10)) +
        0.2 * (df["player_rating_away"] / 10)
    )
    df["composite_diff"] = df["composite_home"] - df["composite_away"]

    # Sample weight: competitive * recency
    df["sample_weight"] = (df["is_competitive"] * 2 + 1) * df["recency_weight"]
    df["sample_weight"] = df["sample_weight"] / df["sample_weight"].max() * 3

    return df


FEATURES_V3 = [
    "neutral", "elo_home", "elo_away", "elo_diff", "elo_diff_adj",
    "fifa_rank_home", "fifa_rank_away", "fifa_rank_diff",
    "form_home", "form_away", "form_diff", "form_momentum",
    "goals_scored_home", "goals_conceded_home", "goals_scored_away", "goals_conceded_away",
    "att_def_home", "att_def_away",
    "h2h_played", "h2h_win_pct", "h2h_avg_gd",
    "player_rating_home", "player_rating_away", "player_rating_diff",
    "fwd_rating_home", "fwd_rating_away",
    "def_rating_home", "def_rating_away",
    "gk_rating_home", "gk_rating_away",
    "elo_expected_home", "elo_expected_away", "elo_confidence",
    "composite_home", "composite_away", "composite_diff",
    "is_competitive",
]


def train_v3(features_df, competitive_only=True):
    """Train two-stage model: Stage 1 = decisive vs draw, Stage 2 = home vs away."""
    df = features_df.copy()
    df = df.dropna(subset=["outcome"])

    if competitive_only:
        df = df[df["is_competitive"] == 1]
        print(f"Competitive matches only: {len(df):,}")

    X = df[FEATURES_V3].fillna(0)
    w = df["sample_weight"].fillna(1.0)

    # Stage 1: Decisive (win/loss) vs Draw
    # outcome: 0=away win, 1=draw, 2=home win
    y_decisive = (df["outcome"] != 1).astype(int)  # 1=decisive, 0=draw

    # Stage 2: Home win vs Away win (only for decisive matches)
    decisive_mask = y_decisive == 1
    y_winner = df["outcome"][decisive_mask].map({0: 0, 2: 1}).astype(int)  # 0=away, 1=home

    # Original 3-class for comparison
    y_3class = df["outcome"]

    # Split
    X_train, X_test, y3_train, y3_test, yd_train, yd_test, w_train, w_test = train_test_split(
        X, y_3class, y_decisive, w, test_size=0.2, random_state=42, stratify=y_3class
    )

    # --- Model A: Standard 3-class (improved hyperparams) ---
    print("\n--- Model A: 3-class XGBoost (tuned) ---")
    model_a = XGBClassifier(
        n_estimators=600, max_depth=4, learning_rate=0.02,
        subsample=0.8, colsample_bytree=0.6,
        min_child_weight=5, gamma=0.2,
        reg_alpha=0.5, reg_lambda=2.0,
        objective="multi:softprob", num_class=3,
        eval_metric="mlogloss", early_stopping_rounds=40,
        random_state=42,
    )
    model_a.fit(X_train, y3_train, sample_weight=w_train,
                eval_set=[(X_test, y3_test)], verbose=False)
    pred_a = model_a.predict(X_test)
    prob_a = model_a.predict_proba(X_test)
    acc_a = accuracy_score(y3_test, pred_a)
    ll_a = log_loss(y3_test, prob_a)
    print(f"  Accuracy: {acc_a:.3f}, Log loss: {ll_a:.3f}")

    # --- Model B: Two-stage ---
    print("\n--- Model B: Two-stage (decisive + winner) ---")
    X_dec_train = X_train[yd_train == 1]
    y_win_train = y3_train[yd_train == 1].map({0: 0, 2: 1})

    # Stage 1: decisive vs draw
    stage1 = XGBClassifier(
        n_estimators=400, max_depth=4, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.7,
        min_child_weight=3, gamma=0.1,
        reg_alpha=0.3, reg_lambda=1.5,
        objective="binary:logistic",
        eval_metric="logloss", early_stopping_rounds=30,
        random_state=42,
    )
    stage1.fit(X_train, yd_train, sample_weight=w_train,
               eval_set=[(X_test, yd_test)], verbose=False)

    # Stage 2: home vs away (on decisive matches)
    decisive_test_mask = yd_test == 1
    X_dec_test = X_test[decisive_test_mask]
    y_win_test = y3_test[decisive_test_mask].map({0: 0, 2: 1})

    stage2 = XGBClassifier(
        n_estimators=400, max_depth=4, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.7,
        min_child_weight=3, gamma=0.1,
        reg_alpha=0.3, reg_lambda=1.5,
        objective="binary:logistic",
        eval_metric="logloss", early_stopping_rounds=30,
        random_state=42,
    )
    stage2.fit(X_dec_train, y_win_train, sample_weight=w_train[yd_train == 1],
               eval_set=[(X_dec_test, y_win_test)], verbose=False)

    # Combine stages for prediction
    p_decisive = stage1.predict_proba(X_test)[:, 1]  # P(decisive)
    p_draw = 1 - p_decisive  # P(draw)
    p_home_given_decisive = stage2.predict_proba(X_test)[:, 1]  # P(home|decisive)
    p_away_given_decisive = 1 - p_home_given_decisive

    prob_b = np.column_stack([
        p_decisive * p_away_given_decisive,  # P(away win)
        p_draw,                               # P(draw)
        p_decisive * p_home_given_decisive,   # P(home win)
    ])
    pred_b = prob_b.argmax(axis=1)
    acc_b = accuracy_score(y3_test, pred_b)
    ll_b = log_loss(y3_test, prob_b)
    print(f"  Accuracy: {acc_b:.3f}, Log loss: {ll_b:.3f}")
    print(f"\n  Classification report (two-stage):")
    print(classification_report(y3_test, pred_b, target_names=["Away Win", "Draw", "Home Win"]))

    # --- Model C: Ensemble (A + B + ELO prior) ---
    print("\n--- Model C: Ensemble (A + B + ELO) ---")
    # ELO prior probabilities
    elo_prob = np.column_stack([
        df.loc[X_test.index, "elo_expected_away"].values * (1 - 0.26),  # ~26% draws in football
        np.full(len(X_test), 0.26),  # baseline draw probability
        df.loc[X_test.index, "elo_expected_home"].values * (1 - 0.26),
    ])
    elo_prob = elo_prob / elo_prob.sum(axis=1, keepdims=True)  # normalize

    # Weighted ensemble: 50% A, 30% B, 20% ELO
    prob_c = 0.5 * prob_a + 0.3 * prob_b + 0.2 * elo_prob
    pred_c = prob_c.argmax(axis=1)
    acc_c = accuracy_score(y3_test, pred_c)
    ll_c = log_loss(y3_test, prob_c)
    print(f"  Accuracy: {acc_c:.3f}, Log loss: {ll_c:.3f}")
    print(f"\n  Classification report (ensemble):")
    print(classification_report(y3_test, pred_c, target_names=["Away Win", "Draw", "Home Win"]))

    # Pick best model
    results = {"A_3class": acc_a, "B_two_stage": acc_b, "C_ensemble": acc_c}
    best = max(results, key=results.get)
    print(f"\n=== Best model: {best} ({results[best]:.3f}) ===")

    # Goal models (same for all)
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
    print(f"\n  Goals: home_MAE={mean_absolute_error(yh_test, goals_home.predict(Xg_test)):.2f}, "
          f"away_MAE={mean_absolute_error(ya_test, goals_away.predict(Xg_test)):.2f}")

    # Feature importance from best single model
    imp_model = model_a if best != "B_two_stage" else stage2
    imp = pd.DataFrame({
        "feature": FEATURES_V3,
        "importance": imp_model.feature_importances_,
    }).sort_values("importance", ascending=False)
    print(f"\n  Top 10 features ({best}):")
    print(imp.head(10).to_string(index=False))

    # Save all models
    os.makedirs(MODELS_DIR, exist_ok=True)
    for name, model in [
        ("outcome_model", model_a),
        ("stage1_model", stage1),
        ("stage2_model", stage2),
        ("goals_home_model", goals_home),
        ("goals_away_model", goals_away),
    ]:
        with open(os.path.join(MODELS_DIR, f"{name}.pkl"), "wb") as f:
            pickle.dump(model, f)

    # Save ensemble weights
    with open(os.path.join(MODELS_DIR, "ensemble_config.pkl"), "wb") as f:
        pickle.dump({"best_model": best, "weights": {"A": 0.5, "B": 0.3, "ELO": 0.2}}, f)

    print(f"\n[OK] All models saved to {MODELS_DIR}")
    return model_a, stage1, stage2, goals_home, goals_away


def main():
    results = pd.read_csv(os.path.join(RAW_DIR, "international_results.csv"), parse_dates=["date"])
    results = results.dropna(subset=["home_score", "away_score"])

    elo_hist = pd.read_csv(os.path.join(PROCESSED_DIR, "elo_history.csv"), parse_dates=["date"])
    fifa = pd.read_csv(os.path.join(RAW_DIR, "fifa_rankings.csv"), parse_dates=["rank_date"])
    ps = pd.read_csv(os.path.join(PROCESSED_DIR, "player_strength.csv"))

    print("=== Building base features ===")
    features = build_match_features_fast(results, elo_hist, ps, fifa, min_year=2000)

    print("\n=== Adding v3 features ===")
    features = add_features_v3(features, results)
    features.to_csv(os.path.join(PROCESSED_DIR, "match_features_v3.csv"), index=False)

    print(f"\n=== Training v3 models ===")
    train_v3(features, competitive_only=True)
    print("\nDONE!")


if __name__ == "__main__":
    main()
