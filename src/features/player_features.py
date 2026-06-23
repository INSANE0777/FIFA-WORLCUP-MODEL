"""
Player feature engineering: aggregate individual player ratings
into team-level strength metrics.
"""
import os
import pandas as pd
import numpy as np

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")

# Position weights for team strength calculation
POSITION_WEIGHTS = {
    "GK": 0.8,   # Goalkeepers have less influence on scoring
    "CB": 1.0, "LB": 0.9, "RB": 0.9, "LWB": 0.9, "RWB": 0.9,
    "CDM": 1.1, "CM": 1.2, "CAM": 1.3,
    "LM": 1.0, "RM": 1.0, "LW": 1.2, "RW": 1.2,
    "CF": 1.4, "ST": 1.4, "LF": 1.3, "RF": 1.3,
}


def normalize_position(pos):
    """Normalize various position formats to a standard key."""
    if pos is None or pd.isna(pos):
        return "CM"  # default
    pos = str(pos).upper().strip()
    # Handle composite positions like "CB, RB"
    pos = pos.split(",")[0].strip()
    pos = pos.split("/")[0].strip()
    return pos


def compute_team_player_strength(player_ratings_df):
    """
    Aggregate player ratings into team-level strength metrics.
    Returns a DataFrame with one row per team.
    """
    if player_ratings_df is None or player_ratings_df.empty:
        return pd.DataFrame()

    df = player_ratings_df.copy()
    df["position_norm"] = df["position"].apply(normalize_position)
    df["weight"] = df["position_norm"].map(POSITION_WEIGHTS).fillna(1.0)
    df["weighted_rating"] = df["rating"] * df["weight"]

    results = []
    for team, group in df.groupby("wc_team"):
        # Sort by rating descending and take top 26 (WC squad size)
        top_squad = group.nlargest(26, "rating")

        results.append({
            "team": team,
            "squad_size": len(top_squad),
            "avg_rating": top_squad["rating"].mean(),
            "top_11_avg": top_squad.nlargest(11, "rating")["rating"].mean(),
            "top_11_weighted": top_squad.nlargest(11, "rating")["weighted_rating"].mean(),
            "max_rating": top_squad["rating"].max(),
            "min_rating": top_squad["rating"].min(),
            "rating_std": top_squad["rating"].std(),
            "gk_rating": top_squad[top_squad["position_norm"] == "GK"]["rating"].mean() if not top_squad[top_squad["position_norm"] == "GK"].empty else None,
            "def_avg": top_squad[top_squad["position_norm"].isin(["CB", "LB", "RB", "LWB", "RWB"])]["rating"].mean() if not top_squad[top_squad["position_norm"].isin(["CB", "LB", "RB", "LWB", "RWB"])].empty else None,
            "mid_avg": top_squad[top_squad["position_norm"].isin(["CDM", "CM", "CAM", "LM", "RM"])]["rating"].mean() if not top_squad[top_squad["position_norm"].isin(["CDM", "CM", "CAM", "LM", "RM"])].empty else None,
            "fwd_avg": top_squad[top_squad["position_norm"].isin(["LW", "RW", "CF", "ST", "LF", "RF"])]["rating"].mean() if not top_squad[top_squad["position_norm"].isin(["LW", "RW", "CF", "ST", "LF", "RF"])].empty else None,
        })

    return pd.DataFrame(results).sort_values("top_11_avg", ascending=False)


def merge_club_stats_to_players(player_ratings_df, club_stats_df):
    """
    Merge FBref club performance stats onto player rating records.
    Matches by player name (fuzzy) or SoFIFA ID if available.
    """
    if club_stats_df is None or club_stats_df.empty:
        print("No club stats to merge.")
        return player_ratings_df

    # Try to merge on name (basic — could use fuzzy matching)
    # FBref columns vary, so we'll do a simple name match
    if "player" in club_stats_df.columns:
        club_stats_df = club_stats_df.rename(columns={"player": "name"})

    # Select relevant stats columns
    stat_cols = []
    for col in ["goals", "assists", "xg", "xag", "minutes", "games", "passes_total"]:
        if col in club_stats_df.columns:
            stat_cols.append(col)

    if not stat_cols:
        print("No recognizable stat columns found in club stats.")
        return player_ratings_df

    # Take most recent season per player
    if "season" in club_stats_df.columns:
        recent = club_stats.sort_values("season").groupby("name").last().reset_index()
    else:
        recent = club_stats_df.drop_duplicates(subset="name", keep="last")

    merge_cols = ["name"] + stat_cols
    merged = player_ratings_df.merge(
        recent[merge_cols], on="name", how="left", suffixes=("", "_club")
    )
    print(f"Merged club stats: {merged[stat_cols[0]].notna().sum()}/{len(merged)} players matched")
    return merged


def main():
    ratings_path = os.path.join(RAW_DIR, "player_ratings.csv")
    if not os.path.exists(ratings_path):
        print("ERROR: Run fetch_player_ratings.py first!")
        return

    ratings = pd.read_csv(ratings_path)
    print(f"Loaded {len(ratings)} player ratings")

    strength = compute_team_player_strength(ratings)

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    path = os.path.join(PROCESSED_DIR, "player_strength.csv")
    strength.to_csv(path, index=False)
    print(f"\n[OK] Team player strength saved to {path}")
    print(strength[["team", "avg_rating", "top_11_avg", "fwd_avg", "mid_avg", "def_avg", "gk_rating"]].to_string(index=False))

    # Try merging club stats if available
    club_path = os.path.join(RAW_DIR, "club_player_stats.csv")
    if os.path.exists(club_path):
        print("\nMerging club stats...")
        club = pd.read_csv(club_path)
        merged = merge_club_stats_to_players(ratings, club)
        merged_path = os.path.join(PROCESSED_DIR, "player_ratings_with_club.csv")
        merged.to_csv(merged_path, index=False)
        print(f"[OK] Merged data saved to {merged_path}")


if __name__ == "__main__":
    main()
