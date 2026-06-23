"""
Build team-level player strength features from FotMob player data.
Converts individual player stats into aggregated team strength metrics.
"""
import os
import ast
import pandas as pd
import numpy as np

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")

# Map FotMob position labels to standard positions for weighting
POSITION_MAP = {
    "Keeper": "GK", "GK": "GK", "keeper": "GK", "keeper_long": "GK",
    "Center Back": "CB", "Right Back": "RB", "Left Back": "LB",
    "Right Wing-Back": "RWB", "Left Wing-Back": "LWB",
    "Defensive Midfielder": "CDM", "Central Midfielder": "CM",
    "Attacking Midfielder": "CAM", "Right Midfielder": "RM",
    "Left Midfielder": "LM", "Right Winger": "RW", "Left Winger": "LW",
    "Striker": "ST", "Forward": "ST", "forward": "ST",
    "defender": "CB", "midfielder": "CM",
}

# Position weights for team strength
POSITION_WEIGHTS = {
    "GK": 0.8, "CB": 1.0, "LB": 0.9, "RB": 0.9, "LWB": 0.9, "RWB": 0.9,
    "CDM": 1.1, "CM": 1.2, "CAM": 1.3, "LM": 1.0, "RM": 1.0,
    "LW": 1.2, "RW": 1.2, "CF": 1.4, "ST": 1.4, "LF": 1.3, "RF": 1.3,
}


def clean_position(pos_str):
    """Convert FotMob position dict string to standard position code."""
    if pd.isna(pos_str) or not pos_str:
        return "CM"
    try:
        if isinstance(pos_str, str) and pos_str.startswith("{"):
            d = ast.literal_eval(pos_str)
            label = d.get("label", d.get("key", ""))
        else:
            label = str(pos_str)
        # Map to standard
        for key, val in POSITION_MAP.items():
            if key.lower() in label.lower():
                return val
        return "CM"
    except:
        return "CM"


def compute_team_player_strength(player_df, top_n=26):
    """
    Aggregate FotMob player data into team-level strength metrics.
    Uses match_rating as the primary quality metric.
    """
    if player_df is None or player_df.empty:
        return pd.DataFrame()

    df = player_df.copy()
    df["position_clean"] = df["position"].apply(clean_position)

    # Filter out coaches only (keep all player positions including GK)
    df = df[df["position"].apply(lambda x: "Coach" not in str(x) and "coach" not in str(x).lower())]

    # Fill missing ratings with median
    median_rating = df["match_rating"].median()
    if pd.isna(median_rating):
        median_rating = 6.5
    df["match_rating"] = df["match_rating"].fillna(median_rating)

    # Fill missing market values with 0
    df["market_value_eur_m"] = df["market_value_eur_m"].fillna(0)

    # Fill missing goals/assists with 0
    df["goals"] = df["goals"].fillna(0)
    df["assists"] = df["assists"].fillna(0)

    # Position weights
    df["weight"] = df["position_clean"].map(POSITION_WEIGHTS).fillna(1.0)
    df["weighted_rating"] = df["match_rating"] * df["weight"]

    results = []
    for team, group in df.groupby("national_team"):
        top = group.nlargest(top_n, "match_rating")
        top11 = group.nlargest(11, "match_rating")

        # Position-specific averages
        gks = top[top["position_clean"] == "GK"]
        defs = top[top["position_clean"].isin(["CB", "LB", "RB", "LWB", "RWB"])]
        mids = top[top["position_clean"].isin(["CDM", "CM", "CAM", "LM", "RM"])]
        fwds = top[top["position_clean"].isin(["LW", "RW", "ST", "CF"])]

        results.append({
            "team": team,
            "squad_size": len(top),
            "avg_rating": round(top["match_rating"].mean(), 2),
            "top_11_avg": round(top11["match_rating"].mean(), 2),
            "top_11_weighted": round(top11["weighted_rating"].mean(), 2),
            "max_rating": round(top["match_rating"].max(), 2),
            "rating_std": round(top["match_rating"].std(), 2),
            "gk_rating": round(gks["match_rating"].mean(), 2) if not gks.empty else None,
            "def_avg": round(defs["match_rating"].mean(), 2) if not defs.empty else None,
            "mid_avg": round(mids["match_rating"].mean(), 2) if not mids.empty else None,
            "fwd_avg": round(fwds["match_rating"].mean(), 2) if not fwds.empty else None,
            "total_market_value_m": round(top["market_value_eur_m"].sum(), 2),
            "avg_market_value_m": round(top["market_value_eur_m"].mean(), 2),
            "total_goals": int(top["goals"].sum()),
            "total_assists": int(top["assists"].sum()),
            "top_scorer_goals": int(top["goals"].max()) if not top.empty else 0,
        })

    return pd.DataFrame(results).sort_values("top_11_avg", ascending=False)


def main():
    path = os.path.join(RAW_DIR, "fotmob_players.csv")
    if not os.path.exists(path):
        print("ERROR: fotmob_players.csv not found. Run fetch_fotmob_player_stats.py first.")
        return

    df = pd.read_csv(path)
    print(f"Loaded {len(df)} player records from FotMob")

    strength = compute_team_player_strength(df)

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    out_path = os.path.join(PROCESSED_DIR, "player_strength.csv")
    strength.to_csv(out_path, index=False)
    print(f"\n[OK] Team player strength saved to {out_path}")

    print(f"\n--- Team player strength (sorted by top-11 avg rating) ---")
    cols = ["team", "avg_rating", "top_11_avg", "fwd_avg", "mid_avg", "def_avg", "gk_rating", "total_market_value_m"]
    print(strength[[c for c in cols if c in strength.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
