"""
Fetch all 48 World Cup 2026 squads from FotMob via HTML scraping.
Then fetch detailed stats for each player via the playerData API.

Works by:
1. Fetching squad page HTML for each team
2. Parsing player links (href=/players/{id}/{name}) from HTML
3. Calling playerData API for each player to get stats
"""
import os
import time
import json
import re
import requests
import pandas as pd
from bs4 import BeautifulSoup

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")
BASE = "https://www.fotmob.com"

HTML_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

API_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json, text/plain, */*",
    "Origin": "https://www.fotmob.com",
    "Referer": "https://www.fotmob.com/",
}


def load_team_ids():
    path = os.path.join(RAW_DIR, "fotmob_team_ids.json")
    with open(path) as f:
        return json.load(f)


def slugify(name):
    s = name.lower().strip()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    return s.strip("-")


def scrape_squad_from_html(team_id, team_name):
    """
    Scrape player IDs and names from the squad page HTML.
    Returns list of {fotmob_id, name, national_team}.
    """
    slug = slugify(team_name)
    url = f"{BASE}/teams/{team_id}/squad/{slug}"
    players = []

    try:
        r = requests.get(url, headers=HTML_HEADERS, timeout=15)
        if r.status_code != 200:
            # Try overview page
            url = f"{BASE}/teams/{team_id}"
            r = requests.get(url, headers=HTML_HEADERS, timeout=15)

        if r.status_code != 200:
            print(f"    HTTP {r.status_code}")
            return []

        soup = BeautifulSoup(r.content, "html.parser")

        # Find all player links
        player_links = soup.find_all("a", href=re.compile(r"/players/\d+"))

        seen_ids = set()
        for link in player_links:
            href = link.get("href", "")
            pid_match = re.search(r"/players/(\d+)", href)
            if not pid_match:
                continue
            pid = int(pid_match.group(1))
            name = link.get_text(strip=True)

            # Filter out non-players (coaches have /players/ links too sometimes)
            if pid in seen_ids or not name or len(name) < 2:
                continue
            # Skip common non-player text
            skip_names = {"Coach", "Injury", "Suspended", "View profile"}
            if name in skip_names:
                continue

            seen_ids.add(pid)
            players.append({
                "fotmob_id": pid,
                "name": name,
                "national_team": team_name,
            })

        # Also try to extract position and club from table rows
        # Find the table containing players
        tables = soup.find_all("table")
        for table in tables:
            rows = table.find_all("tr")
            for row in rows:
                cells = row.find_all("td")
                if len(cells) < 2:
                    continue
                # Find player link in this row
                plink = row.find("a", href=re.compile(r"/players/\d+"))
                if not plink:
                    continue
                pid_match = re.search(r"/players/(\d+)", plink.get("href", ""))
                if not pid_match:
                    continue
                pid = int(pid_match.group(1))

                # Get all cell texts
                texts = [c.get_text(strip=True) for c in cells]
                # Position is often first cell, club is another
                for p in players:
                    if p["fotmob_id"] == pid:
                        # Try to assign position and club from cell texts
                        name_idx = -1
                        for i, t in enumerate(texts):
                            if t == p["name"]:
                                name_idx = i
                                break
                        if name_idx >= 0:
                            # Position is usually before or after name
                            pos_candidates = [t for t in texts if t in
                                ["GK", "CB", "LB", "RB", "LWB", "RWB", "CDM", "CM",
                                 "CAM", "LM", "RM", "LW", "RW", "CF", "ST", "LF", "RF",
                                 "Defender", "Midfielder", "Forward", "Goalkeeper"]]
                            if pos_candidates:
                                p["position"] = pos_candidates[0]
                            # Club is usually after name (not the position or age)
                            for t in texts[name_idx+1:]:
                                if t and t not in [p.get("position", ""), ""] and not t.isdigit():
                                    p["club"] = t
                                    break
                        break

    except Exception as e:
        print(f"    Error: {e}")

    return players


def fetch_player_stats_api(player_id):
    """Fetch detailed player data from FotMob API."""
    url = f"{BASE}/api/data/playerData?id={player_id}"
    try:
        r = requests.get(url, headers=API_HEADERS, timeout=15)
        if r.status_code != 200:
            return None
        return r.json()
    except:
        return None


def parse_mv(val):
    """Parse market value string to float (millions EUR)."""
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
    """Extract key stats from playerData API response."""
    if not pdata:
        return {}

    r = {
        "position": pdata.get("positionDescription", {}).get("primaryPosition", ""),
        "club": pdata.get("primaryTeam", {}).get("teamName", ""),
        "is_captain": pdata.get("isCaptain", False),
    }

    # Market value
    mv = pdata.get("marketValues") or {}
    vals = mv.get("values") or []
    if vals and isinstance(vals, list) and len(vals) > 0:
        r["market_value_eur_m"] = parse_mv(vals[-1].get("value"))

    # Age
    birth = pdata.get("birthDate", {}).get("utcTime", "")
    if birth:
        try:
            from datetime import datetime
            bd = datetime.fromisoformat(birth.replace("Z", "+00:00"))
            r["age"] = int((datetime(2026, 6, 11) - bd).days / 365.25)
        except:
            pass

    # League + season
    main = pdata.get("mainLeague", {})
    r["league"] = main.get("leagueName", "")
    r["season"] = main.get("season", "")

    # Stats from statSeasons (most recent)
    seasons = pdata.get("statSeasons", [])
    if seasons:
        fs = seasons[0]
        sections = fs.get("firstSeasonStats", {}).get("statsSection", [])
        for section in sections:
            for stat in section.get("stats", []):
                title = stat.get("title", "").lower()
                val = stat.get("statValue") or stat.get("value")
                if "goal" == title or title == "goals":
                    r["goals"] = val
                elif "assist" == title or title == "assists":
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

    # Fallback to mainLeague stats
    ms = main.get("stats", [])
    if isinstance(ms, list):
        for stat in ms:
            title = stat.get("title", "").lower()
            val = stat.get("statValue") or stat.get("value")
            if "goals" == title and "goals" not in r:
                r["goals"] = val
            elif "assists" == title and "assists" not in r:
                r["assists"] = val
            elif "rating" in title and "match_rating" not in r:
                r["match_rating"] = val

    r["recent_matches"] = len(pdata.get("recentMatches", []))
    return r


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    team_ids = load_team_ids()
    print(f"Loaded {len(team_ids)} team IDs\n")

    # Step 1: Scrape all squads
    print("=== STEP 1: Scraping squads for 48 teams ===")
    all_players = []

    for i, (team_name, team_id) in enumerate(sorted(team_ids.items())):
        print(f"[{i+1}/48] {team_name}...", end=" ", flush=True)
        players = scrape_squad_from_html(team_id, team_name)
        print(f"{len(players)} players")
        all_players.extend(players)
        time.sleep(0.8)

    print(f"\nTotal players across all squads: {len(all_players)}")

    # Save squad list immediately
    squad_df = pd.DataFrame(all_players)
    squad_path = os.path.join(RAW_DIR, "fotmob_squads.csv")
    squad_df.to_csv(squad_path, index=False)
    print(f"[OK] Squad list saved to {squad_path}")

    # Step 2: Fetch detailed stats via API
    print(f"\n=== STEP 2: Fetching detailed stats for {len(all_players)} players ===")
    detailed = []

    for i, p in enumerate(all_players):
        if (i + 1) % 50 == 0:
            print(f"  Progress: {i+1}/{len(all_players)}", flush=True)

        stats = fetch_player_stats_api(p["fotmob_id"])
        parsed = extract_stats(stats) if stats else {}

        record = {
            "fotmob_id": p["fotmob_id"],
            "name": p["name"],
            "national_team": p["national_team"],
            "position": parsed.get("position", p.get("position", "")),
            "club": parsed.get("club", p.get("club", "")),
            "age": parsed.get("age"),
            "market_value_eur_m": parsed.get("market_value_eur_m"),
            "league": parsed.get("league", ""),
            "season": parsed.get("season", ""),
            "goals": parsed.get("goals"),
            "assists": parsed.get("assists"),
            "appearances": parsed.get("appearances"),
            "minutes": parsed.get("minutes"),
            "match_rating": parsed.get("match_rating"),
            "xg": parsed.get("xg"),
            "xa": parsed.get("xa"),
            "recent_matches": parsed.get("recent_matches", 0),
            "is_captain": parsed.get("is_captain", False),
        }
        detailed.append(record)
        time.sleep(0.3)

    df = pd.DataFrame(detailed)
    path = os.path.join(RAW_DIR, "fotmob_players.csv")
    df.to_csv(path, index=False)
    print(f"\n[OK] {len(df)} player records saved to {path}")

    if not df.empty:
        print(f"\n--- Players per team ---")
        print(df.groupby("national_team").size().sort_values(ascending=False).to_string())

        print(f"\n--- Top 20 by match rating ---")
        rated = df[df["match_rating"].notna()].sort_values("match_rating", ascending=False).head(20)
        cols = ["name", "national_team", "position", "club", "goals", "assists", "match_rating"]
        print(rated[[c for c in cols if c in rated.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
