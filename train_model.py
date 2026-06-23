"""
Optimized match feature builder.
Pre-computes form and H2H as time-series lookups for O(n log n) instead of O(n^2).
"""
import os
import sys
import time
import pandas as pd
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.features.elo import compute_elo_history

RAW_DIR = os.path.join(os.path.dirname(__file__), "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")


def precompute_form_history(results_df, window=10):
    """
    Pre-compute rolling form for each team at each match date.
    Returns a dict: (team, date_string) -> form_dict
    This is O(n) — single pass through sorted matches.
    """
    df = results_df.sort_values("date").copy()
    
    # Track recent results per team
    team_history = defaultdict(list)  # team -> [(date, goals_scored, goals_conceded, result)]
    form_lookup = {}  # (team, date) -> form_dict
    
    for _, row in df.iterrows():
        home = row["home_team"]
        away = row["away_team"]
        date = row["date"]
        date_str = date.strftime("%Y-%m-%d")
        
        # Compute form for both teams BEFORE this match
        for team in [home, away]:
            hist = team_history[team]
            recent = hist[-window:] if len(hist) >= window else hist
            
            if recent:
                wins = sum(1 for _, _, _, r in recent if r == "W")
                draws = sum(1 for _, _, _, r in recent if r == "D")
                total = len(recent)
                gs = [g for _, g, _, _ in recent]
                gc = [c for _, _, c, _ in recent]
                form = {
                    "form_points": (wins * 3 + draws) / total,
                    "avg_goals_scored": np.mean(gs),
                    "avg_goals_conceded": np.mean(gc),
                }
            else:
                form = {"form_points": 1.0, "avg_goals_scored": 1.0, "avg_goals_conceded": 1.0}
            
            form_lookup[(team, date_str)] = form
        
        # Update history after match
        if row["home_score"] > row["away_score"]:
            team_history[home].append((date, row["home_score"], row["away_score"], "W"))
            team_history[away].append((date, row["away_score"], row["home_score"], "L"))
        elif row["home_score"] == row["away_score"]:
            team_history[home].append((date, row["home_score"], row["away_score"], "D"))
            team_history[away].append((date, row["away_score"], row["home_score"], "D"))
        else:
            team_history[home].append((date, row["home_score"], row["away_score"], "L"))
            team_history[away].append((date, row["away_score"], row["home_score"], "W"))
    
    return form_lookup


def precompute_h2h(results_df):
    """
    Pre-compute head-to-head records incrementally.
    Returns a dict: (team_a, team_b) -> {played, wins, draws, goal_diffs}
    Only stores cumulative H2H up to each match date.
    """
    df = results_df.sort_values("date").copy()
    
    h2h_accumulator = defaultdict(lambda: {"played": 0, "wins": 0, "draws": 0, "goal_diffs": []})
    h2h_lookup = {}  # (team_a, team_b, date_str) -> h2h_dict
    
    for _, row in df.iterrows():
        home = row["home_team"]
        away = row["away_team"]
        date_str = row["date"].strftime("%Y-%m-%d")
        
        # Record H2H state BEFORE this match (from home team's perspective)
        key = (home, away)
        state = h2h_accumulator[key]
        if state["played"] > 0:
            h2h_lookup[(home, away, date_str)] = {
                "h2h_played": state["played"],
                "h2h_win_pct": state["wins"] / state["played"],
                "h2h_avg_goal_diff": np.mean(state["goal_diffs"]) if state["goal_diffs"] else 0.0,
            }
        else:
            h2h_lookup[(home, away, date_str)] = {"h2h_played": 0, "h2h_win_pct": 0.5, "h2h_avg_goal_diff": 0.0}
        
        # Also from away team's perspective
        key_rev = (away, home)
        state_rev = h2h_accumulator[key_rev]
        if state_rev["played"] > 0:
            h2h_lookup[(away, home, date_str)] = {
                "h2h_played": state_rev["played"],
                "h2h_win_pct": state_rev["wins"] / state_rev["played"],
                "h2h_avg_goal_diff": np.mean(state_rev["goal_diffs"]) if state_rev["goal_diffs"] else 0.0,
            }
        else:
            h2h_lookup[(away, home, date_str)] = {"h2h_played": 0, "h2h_win_pct": 0.5, "h2h_avg_goal_diff": 0.0}
        
        # Update accumulator after match
        gd = row["home_score"] - row["away_score"]
        state["played"] += 1
        state["goal_diffs"].append(gd)
        if gd > 0:
            state["wins"] += 1
        elif gd == 0:
            state["draws"] += 1
        
        state_rev["played"] += 1
        state_rev["goal_diffs"].append(-gd)
        if -gd > 0:
            state_rev["wins"] += 1
        elif -gd == 0:
            state_rev["draws"] += 1
    
    return h2h_lookup


def build_elo_lookup(elo_hist_df):
    """Build a fast ELO lookup: (team, date_str) -> elo."""
    lookup = {}
    df = elo_hist_df.sort_values(["team", "date"])
    for _, row in df.iterrows():
        lookup[(row["team"], row["date"].strftime("%Y-%m-%d"))] = row["elo"]
    return lookup


def get_latest_elo_fast(elo_lookup, team, date_str):
    """Get latest ELO for a team at or before a given date."""
    # Try exact date first, then walk backwards
    if (team, date_str) in elo_lookup:
        return elo_lookup[(team, date_str)]
    
    # Binary search would be ideal, but for simplicity try recent dates
    # This is still O(1) for most cases since ELO is updated each match day
    # Fall back to the most recent entry we have for this team
    # We'll handle this by pre-building a sorted index per team
    return None  # Will use fallback


def precompute_elo_at_each_date(elo_hist_df):
    """
    Build a per-team sorted list of (date, elo) for fast lookups.
    Returns dict: team -> [(date_str, elo), ...] sorted by date.
    """
    lookup = defaultdict(list)
    df = elo_hist_df.sort_values(["team", "date"])
    for _, row in df.iterrows():
        lookup[row["team"]].append((row["date"].strftime("%Y-%m-%d"), row["elo"]))
    return dict(lookup)


def get_elo_at_date_binary(elo_per_team, team, target_date_str):
    """Binary search for ELO at or before a given date."""
    if team not in elo_per_team:
        return 1500.0
    entries = elo_per_team[team]
    # Binary search for the latest entry <= target_date
    lo, hi = 0, len(entries)
    while lo < hi:
        mid = (lo + hi) // 2
        if entries[mid][0] < target_date_str:
            lo = mid + 1
        else:
            hi = mid
    # lo is the first entry >= target_date, so lo-1 is the last entry < target_date
    if lo > 0:
        return float(entries[lo - 1][1])
    return 1500.0


def precompute_fifa_rank_at_date(fifa_df):
    """Build FIFA rank lookup: (country, date_str) -> rank."""
    if fifa_df is None:
        return {}
    lookup = defaultdict(list)
    df = fifa_df.sort_values(["country_full", "rank_date"])
    for _, row in df.iterrows():
        lookup[row["country_full"]].append((row["rank_date"].strftime("%Y-%m-%d"), int(row["rank"])))
    return dict(lookup)


def get_fifa_rank_binary(rank_per_team, team, target_date_str):
    """Binary search for FIFA rank at or before a given date."""
    # Handle name variants
    name_variants = {
        "United States": ["United States", "USA"],
        "Turkey": ["Turkey"],
        "Czech Republic": ["Czech Republic", "Czechia"],
        "Ivory Coast": ["Côte d'Ivoire", "Ivory Coast"],
        "South Korea": ["Korea Republic", "South Korea"],
        "Iran": ["IR Iran", "Iran"],
        "Cape Verde": ["Cape Verde", "Cabo Verde"],
        "DR Congo": ["DR Congo", "Congo DR"],
        "Curacao": ["Curacao", "Curaçao"],
        "Bosnia and Herzegovina": ["Bosnia and Herzegovina"],
    }
    variants = name_variants.get(team, [team])
    
    for v in variants:
        if v not in rank_per_team:
            continue
        entries = rank_per_team[v]
        lo, hi = 0, len(entries)
        while lo < hi:
            mid = (lo + hi) // 2
            if entries[mid][0] <= target_date_str:
                lo = mid + 1
            else:
                hi = mid
        if lo > 0:
            return entries[lo - 1][1]
    return 100


def build_match_features_fast(results_df, elo_hist_df, player_strength_df=None, fifa_rankings_df=None, min_year=2000):
    """
    Optimized feature building using pre-computed lookups.
    O(n log n) instead of O(n^2).
    """
    df = results_df.sort_values("date").copy()
    df = df.dropna(subset=["home_score", "away_score"])
    df["year"] = df["date"].dt.year
    df = df[df["year"] >= min_year]
    print(f"  Building features for {len(df):,} matches (since {min_year})...")
    
    # Pre-compute lookups
    t0 = time.time()
    print("  Pre-computing form history...")
    form_lookup = precompute_form_history(results_df, window=10)
    print(f"    Form lookup: {len(form_lookup):,} entries ({time.time()-t0:.1f}s)")
    
    t1 = time.time()
    print("  Pre-computing H2H history...")
    h2h_lookup = precompute_h2h(results_df)
    print(f"    H2H lookup: {len(h2h_lookup):,} entries ({time.time()-t1:.1f}s)")
    
    t2 = time.time()
    print("  Pre-computing ELO lookup...")
    elo_per_team = precompute_elo_at_each_date(elo_hist_df)
    print(f"    ELO per-team: {len(elo_per_team)} teams ({time.time()-t2:.1f}s)")
    
    t3 = time.time()
    rank_per_team = precompute_fifa_rank_at_date(fifa_rankings_df) if fifa_rankings_df is not None else {}
    print(f"    FIFA rank per-team: {len(rank_per_team)} teams ({time.time()-t3:.1f}s)")
    
    # Player strength lookup
    ps_lookup = {}
    if player_strength_df is not None and not player_strength_df.empty:
        for _, row in player_strength_df.iterrows():
            ps_lookup[row["team"]] = row.to_dict()
    
    # Build features
    t4 = time.time()
    print("  Building match feature matrix...")
    features_list = []
    
    for _, row in df.iterrows():
        home = row["home_team"]
        away = row["away_team"]
        date_str = row["date"].strftime("%Y-%m-%d")
        neutral = int(row.get("neutral", False))
        
        # ELO (binary search)
        home_elo = get_elo_at_date_binary(elo_per_team, home, date_str)
        away_elo = get_elo_at_date_binary(elo_per_team, away, date_str)
        
        # FIFA rank (binary search)
        home_rank = get_fifa_rank_binary(rank_per_team, home, date_str)
        away_rank = get_fifa_rank_binary(rank_per_team, away, date_str)
        
        # Form (pre-computed lookup)
        home_form = form_lookup.get((home, date_str), {"form_points": 1.0, "avg_goals_scored": 1.0, "avg_goals_conceded": 1.0})
        away_form = form_lookup.get((away, date_str), {"form_points": 1.0, "avg_goals_scored": 1.0, "avg_goals_conceded": 1.0})
        
        # H2H (pre-computed lookup)
        h2h = h2h_lookup.get((home, away, date_str), {"h2h_played": 0, "h2h_win_pct": 0.5, "h2h_avg_goal_diff": 0.0})
        
        # Player strength (static)
        home_ps = ps_lookup.get(home, {})
        away_ps = ps_lookup.get(away, {})
        
        features = {
            "date": row["date"],
            "home_team": home,
            "away_team": away,
            "neutral": neutral,
            "elo_home": home_elo,
            "elo_away": away_elo,
            "elo_diff": home_elo - away_elo,
            "elo_diff_adj": (home_elo + 65) - away_elo if not neutral else home_elo - away_elo,
            "fifa_rank_home": home_rank,
            "fifa_rank_away": away_rank,
            "fifa_rank_diff": away_rank - home_rank,
            "form_home": home_form["form_points"],
            "form_away": away_form["form_points"],
            "form_diff": home_form["form_points"] - away_form["form_points"],
            "goals_scored_home": home_form["avg_goals_scored"],
            "goals_conceded_home": home_form["avg_goals_conceded"],
            "goals_scored_away": away_form["avg_goals_scored"],
            "goals_conceded_away": away_form["avg_goals_conceded"],
            "h2h_played": h2h["h2h_played"],
            "h2h_win_pct": h2h["h2h_win_pct"],
            "h2h_avg_gd": h2h["h2h_avg_goal_diff"],
            "player_rating_home": home_ps.get("top_11_avg", 70),
            "player_rating_away": away_ps.get("top_11_avg", 70),
            "player_rating_diff": home_ps.get("top_11_avg", 70) - away_ps.get("top_11_avg", 70),
            "fwd_rating_home": home_ps.get("fwd_avg", 70),
            "fwd_rating_away": away_ps.get("fwd_avg", 70),
            "def_rating_home": home_ps.get("def_avg", 70),
            "def_rating_away": away_ps.get("def_avg", 70),
            "gk_rating_home": home_ps.get("gk_rating", 70),
            "gk_rating_away": away_ps.get("gk_rating", 70),
            "home_score": int(row["home_score"]),
            "away_score": int(row["away_score"]),
            "goal_diff": int(row["home_score"]) - int(row["away_score"]),
            "total_goals": int(row["home_score"]) + int(row["away_score"]),
            "outcome": 2 if row["home_score"] > row["away_score"] else (1 if row["home_score"] == row["away_score"] else 0),
        }
        features_list.append(features)
    
    print(f"  Feature matrix built in {time.time()-t4:.1f}s")
    return pd.DataFrame(features_list)


if __name__ == "__main__":
    from src.models.xgb_model import train_model, save_models, FEATURE_COLS
    
    results = pd.read_csv(os.path.join(RAW_DIR, "international_results.csv"), parse_dates=["date"])
    results = results.dropna(subset=["home_score", "away_score"])
    
    elo_hist = pd.read_csv(os.path.join(PROCESSED_DIR, "elo_history.csv"), parse_dates=["date"])
    
    fifa_path = os.path.join(RAW_DIR, "fifa_rankings.csv")
    fifa = pd.read_csv(fifa_path, parse_dates=["rank_date"]) if os.path.exists(fifa_path) else None
    
    ps_path = os.path.join(PROCESSED_DIR, "player_strength.csv")
    ps = pd.read_csv(ps_path) if os.path.exists(ps_path) else None
    
    print("=== Building match features (optimized) ===")
    t0 = time.time()
    features = build_match_features_fast(results, elo_hist, ps, fifa, min_year=2000)
    print(f"Total time: {time.time()-t0:.1f}s")
    print(f"Features: {features.shape}")
    
    features.to_csv(os.path.join(PROCESSED_DIR, "match_features.csv"), index=False)
    print("[OK] Features saved")
    
    print("\n=== Training XGBoost ===")
    outcome, gh, ga = train_model(features, use_recent_only=False)  # already filtered by min_year
    save_models(outcome, gh, ga)
    print("\nDONE!")
