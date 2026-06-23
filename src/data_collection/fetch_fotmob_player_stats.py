"""
Fetch detailed player stats from FotMob API for all players in the squad list.
Uses the already-saved fotmob_squads.csv to avoid re-scraping.
"""
import os
import time
import json
import requests
import pandas as pd

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")
BASE = "https://www.fotmob.com"

API_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json, text/plain, */*",
    "Origin": "https://www.fotmob.com",
    "Referer": "https://www.fotmob.com/",
}


def parse_mv(val):
    if isinstance(val, (int, float)):
        return float(val)
    if not val:
        return None
    s = str(val).replace("EUR", "").replace("e", "").replace(",", "").strip()
    try:
        if "M" in s:
            return float(s.replace("M", "").strip())
        elif "K" in s:
            return float(s.replace("K", "").strip()) / 1000
        else:
            return float(s) / 1_000_000
    except:
        return None


def extract_stats(pdata):
    if not pdata:
        return {}
    r = {
        "position": pdata.get("positionDescription", {}).get("primaryPosition", "") if isinstance(pdata.get("positionDescription"), dict) else "",
        "club": pdata.get("primaryTeam", {}).get("teamName", "") if isinstance(pdata.get("primaryTeam"), dict) else "",
        "is_captain": pdata.get("isCaptain", False),
    }

    mv = pdata.get("marketValues") or {}
    vals = mv.get("values") or [] if isinstance(mv, dict) else []
    if vals and isinstance(vals, list) and len(vals) > 0:
        r["market_value_eur_m"] = parse_mv(vals[-1].get("value"))

    birth = pdata.get("birthDate", {}).get("utcTime", "") if isinstance(pdata.get("birthDate"), dict) else ""
    if birth:
        try:
            from datetime import datetime
            bd = datetime.fromisoformat(birth.replace("Z", "+00:00"))
            r["age"] = int((datetime(2026, 6, 11) - bd).days / 365.25)
        except:
            pass

    main = pdata.get("mainLeague", {}) or {}
    r["league"] = main.get("leagueName", "") if isinstance(main, dict) else ""
    r["season"] = main.get("season", "") if isinstance(main, dict) else ""

    seasons = pdata.get("statSeasons") or []
    if seasons and isinstance(seasons, list):
        fs = seasons[0]
        sections = (fs.get("firstSeasonStats", {}) or {}).get("statsSection", []) or []
        for section in sections:
            if not isinstance(section, dict):
                continue
            for stat in section.get("stats", []) or []:
                if not isinstance(stat, dict):
                    continue
                title = (stat.get("title") or "").lower()
                val = stat.get("statValue") or stat.get("value")
                if title in ("goal", "goals"):
                    r["goals"] = val
                elif title in ("assist", "assists"):
                    r["assists"] = val
                elif "appearance" in title:
                    r["appearances"] = val
                elif "minute" in title:
                    r["minutes"] = val
                elif title == "rating" or "match rating" in title:
                    r["match_rating"] = val
                elif title == "xg" or "expected goals" in title:
                    r["xg"] = val
                elif title in ("xa", "xag", "expected assists"):
                    r["xa"] = val

    ms = main.get("stats", []) if isinstance(main, dict) else []
    if isinstance(ms, list):
        for stat in ms:
            if not isinstance(stat, dict):
                continue
            title = (stat.get("title") or "").lower()
            val = stat.get("statValue") or stat.get("value")
            if title == "goals" and "goals" not in r:
                r["goals"] = val
            elif title == "assists" and "assists" not in r:
                r["assists"] = val
            elif "rating" in title and "match_rating" not in r:
                r["match_rating"] = val

    r["recent_matches"] = len(pdata.get("recentMatches", []) or [])
    return r


def main():
    squad_path = os.path.join(RAW_DIR, "fotmob_squads.csv")
    if not os.path.exists(squad_path):
        print("ERROR: fotmob_squads.csv not found. Run fetch_fotmob_squads.py first.")
        return

    squad_df = pd.read_csv(squad_path)
    print(f"Loaded {len(squad_df)} players from {squad_df['national_team'].nunique()} teams")

    # Check if we already have partial data
    out_path = os.path.join(RAW_DIR, "fotmob_players.csv")
    existing = None
    if os.path.exists(out_path) and os.path.getsize(out_path) > 10:
        try:
            existing = pd.read_csv(out_path)
        except:
            existing = None
        done_ids = set(existing["fotmob_id"].astype(int))
        remaining = squad_df[~squad_df["fotmob_id"].isin(done_ids)]
        print(f"Already fetched: {len(done_ids)}, remaining: {len(remaining)}")
    else:
        remaining = squad_df
        print(f"Fetching stats for all {len(remaining)} players...")

    detailed = list(existing.to_dict("records")) if existing is not None else []

    for i, (_, p) in enumerate(remaining.iterrows()):
        if (i + 1) % 50 == 0:
            print(f"  Progress: {i+1}/{len(remaining)}", flush=True)
            # Save intermediate results
            if detailed:
                pd.DataFrame(detailed).to_csv(out_path, index=False)

        pid = int(p["fotmob_id"])
        try:
            r = requests.get(f"{BASE}/api/data/playerData?id={pid}", headers=API_HEADERS, timeout=15)
            if r.status_code == 200:
                stats = extract_stats(r.json())
            else:
                stats = {}
        except:
            stats = {}

        record = {
            "fotmob_id": pid,
            "name": p["name"],
            "national_team": p["national_team"],
            "position": stats.get("position", ""),
            "club": stats.get("club", ""),
            "age": stats.get("age"),
            "market_value_eur_m": stats.get("market_value_eur_m"),
            "league": stats.get("league", ""),
            "season": stats.get("season", ""),
            "goals": stats.get("goals"),
            "assists": stats.get("assists"),
            "appearances": stats.get("appearances"),
            "minutes": stats.get("minutes"),
            "match_rating": stats.get("match_rating"),
            "xg": stats.get("xg"),
            "xa": stats.get("xa"),
            "recent_matches": stats.get("recent_matches", 0),
            "is_captain": stats.get("is_captain", False),
        }
        detailed.append(record)
        time.sleep(0.3)

    df = pd.DataFrame(detailed)
    df.to_csv(out_path, index=False)
    print(f"\n[OK] {len(df)} player records saved to {out_path}")

    if not df.empty:
        print(f"\n--- Players per team ---")
        print(df.groupby("national_team").size().sort_values(ascending=False).to_string())

        rated = df[df["match_rating"].notna()]
        if not rated.empty:
            print(f"\n--- Top 20 by match rating ---")
            top = rated.sort_values("match_rating", ascending=False).head(20)
            cols = ["name", "national_team", "position", "club", "goals", "assists", "match_rating"]
            print(top[[c for c in cols if c in top.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
