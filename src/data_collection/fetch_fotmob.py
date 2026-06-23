"""
Fetch World Cup 2026 team IDs, squads, and player data from FotMob API.
Endpoints (confirmed working):
  - https://www.fotmob.com/api/data/matches?date=YYYYMMDD  (all matches by date)
  - https://www.fotmob.com/api/data/playerData?id={player_id}
  - https://www.fotmob.com/api/data/allLeagues

No authentication required. Just need team IDs.
"""
import os
import time
import json
import requests
import pandas as pd

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://www.fotmob.com",
    "Referer": "https://www.fotmob.com/",
}

BASE = "https://www.fotmob.com/api/data"


def fetch_wc_team_ids():
    """
    Fetch all 48 World Cup 2026 team IDs from FotMob by scanning the match schedule.
    Returns dict: team_name -> fotmob_team_id
    """
    # World Cup runs June 11 - July 19, 2026
    # Scan all match days to collect all 48 team IDs
    from datetime import date, timedelta
    
    team_ids = {}
    start = date(2026, 6, 11)
    end = date(2026, 6, 25)  # Group stage runs ~2 weeks
    
    current = start
    while current <= end:
        date_str = current.strftime("%Y%m%d")
        try:
            r = requests.get(f"{BASE}/matches?date={date_str}", headers=HEADERS, timeout=15)
            if r.status_code == 200:
                data = r.json()
                for league in data.get("leagues", []):
                    lid = str(league.get("id", ""))
                    lname = str(league.get("name", "")).lower()
                    if lid == "77" or "world cup" in lname:
                        for m in league.get("matches", []):
                            home = m.get("home", {})
                            away = m.get("away", {})
                            if home.get("id"):
                                team_ids[home["name"]] = home["id"]
                            if away.get("id"):
                                team_ids[away["name"]] = away["id"]
                        break
        except Exception as e:
            print(f"  Error for {date_str}: {e}")
        current += timedelta(days=1)
    
    return team_ids


def fetch_team_squad(team_id, team_name):
    """
    Fetch squad/players for a team from FotMob.
    The team page returns __NEXT_DATA__ with squad info.
    """
    url = f"https://www.fotmob.com/teams/{team_id}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code != 200:
            # Try with slug
            slug = team_name.lower().replace(" ", "-")
            url2 = f"https://www.fotmob.com/teams/{team_id}/{slug}"
            r = requests.get(url2, headers=HEADERS, timeout=15)

        if r.status_code != 200:
            print(f"    HTTP {r.status_code} for team {team_name}")
            return []

        from bs4 import BeautifulSoup
        soup = BeautifulSoup(r.content, "html.parser")
        next_data = soup.find("script", {"id": "__NEXT_DATA__"})
        if not next_data:
            print(f"    No __NEXT_DATA__ for team {team_name}")
            return []

        data = json.loads(next_data.string)
        # Navigate the nested structure to find squad
        props = data.get("props", {}).get("pageProps", {})
        
        # Try fallback path (team data is often in fallback)
        fallback = props.get("fallback", {})
        # Look for squad data in fallback keys
        squad = []
        for key, val in fallback.items():
            if "squad" in key.lower() or "player" in key.lower():
                if isinstance(val, dict):
                    players = val.get("players", val.get("squad", []))
                    if isinstance(players, list):
                        for p in players:
                            squad.append({
                                "fotmob_id": p.get("id"),
                                "name": p.get("name"),
                                "position": p.get("position"),
                                "rating": p.get("rating") or p.get("overallRating"),
                            })
        
        if not squad:
            # Try content path
            content = props.get("content", {})
            if isinstance(content, dict):
                tabs = content.get("tabs", {})
                if isinstance(tabs, dict):
                    squad_tab = tabs.get("squad", {})
                    if isinstance(squad_tab, dict):
                        for p in squad_tab.get("players", []):
                            squad.append({
                                "fotmob_id": p.get("id"),
                                "name": p.get("name"),
                                "position": p.get("position"),
                                "rating": p.get("rating"),
                            })

        return squad

    except Exception as e:
        print(f"    Error fetching team {team_name}: {e}")
        return []


def fetch_player_data(player_id):
    """
    Fetch detailed player data from FotMob API.
    Endpoint: https://www.fotmob.com/api/data/playerData?id={player_id}
    Returns: dict with player stats, career, market value, etc.
    """
    url = f"{BASE}/playerData?id={player_id}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code != 200:
            return None
        return r.json()
    except Exception as e:
        return None


def fetch_all_wc_data():
    """
    Full pipeline:
    1. Get all 48 WC team IDs from match schedule
    2. Get squad for each team
    3. Get detailed stats for each player
    4. Save everything
    """
    os.makedirs(RAW_DIR, exist_ok=True)

    # Step 1: Get team IDs
    print("Step 1: Fetching World Cup 2026 team IDs from match schedule...")
    team_ids = fetch_wc_team_ids()
    print(f"  Found {len(team_ids)} teams")

    # Save team ID mapping
    path = os.path.join(RAW_DIR, "fotmob_team_ids.json")
    with open(path, "w") as f:
        json.dump(team_ids, f, indent=2)
    print(f"  Saved to {path}")

    for name, tid in sorted(team_ids.items()):
        print(f"    {name}: {tid}")

    # Step 2: Fetch squads via playerData for known players
    # Since team page scraping may not work perfectly, we'll also try
    # fetching match details which include lineups with player IDs
    
    print("\nStep 2: Fetching match details to get player IDs...")
    # Get a few matches to extract player IDs
    all_players = {}
    from datetime import date, timedelta
    current = date(2026, 6, 11)
    end = date(2026, 6, 25)
    
    while current <= end and len(all_players) < 500:
        date_str = current.strftime("%Y%m%d")
        try:
            r = requests.get(f"{BASE}/matches?date={date_str}", headers=HEADERS, timeout=15)
            if r.status_code == 200:
                for league in r.json().get("leagues", []):
                    if str(league.get("id", "")) == "77" or "world cup" in str(league.get("name", "")).lower():
                        for m in league.get("matches", []):
                            match_id = m.get("id")
                            if match_id:
                                # Fetch match details for lineups
                                match_data = fetch_match_details(match_id)
                                if match_data:
                                    lineups = extract_lineup_players(match_data)
                                    for p in lineups:
                                        pid = p.get("id")
                                        if pid and pid not in all_players:
                                            all_players[pid] = p
                                            team_name = p.get("teamName", "Unknown")
                                            print(f"    Player: {p.get('name')} ({team_name}) id={pid}")
                                time.sleep(0.5)
                        break
        except Exception:
            pass
        current += timedelta(days=1)
    
    print(f"\n  Found {len(all_players)} unique players from match lineups")

    # Step 3: Fetch detailed player data for each player
    print(f"\nStep 3: Fetching detailed data for {len(all_players)} players...")
    player_records = []
    
    for i, (pid, info) in enumerate(all_players.items()):
        if (i + 1) % 50 == 0:
            print(f"  Progress: {i+1}/{len(all_players)}")
        
        pdata = fetch_player_data(pid)
        if pdata:
            record = {
                "fotmob_id": pid,
                "name": pdata.get("name"),
                "team": info.get("teamName", ""),
                "position": pdata.get("positionDescription", {}).get("primaryPosition", ""),
                "is_captain": pdata.get("isCaptain", False),
                "primary_team": pdata.get("primaryTeam", {}).get("teamName", ""),
                "market_value": extract_market_value(pdata),
                "age": extract_age(pdata),
                # Recent stats from mainLeague
                "league_name": pdata.get("mainLeague", {}).get("leagueName", ""),
                "season": pdata.get("mainLeague", {}).get("season", ""),
                "goals": extract_stat(pdata, "Goals"),
                "assists": extract_stat(pdata, "Assists"),
                "appearances": extract_stat(pdata, "Appearances"),
                "minutes": extract_stat(pdata, "Minutes played"),
                "rating": extract_stat(pdata, "Rating"),
                # Recent matches count
                "recent_matches_count": len(pdata.get("recentMatches", [])),
            }
            player_records.append(record)
        else:
            # Use basic info from lineup
            player_records.append({
                "fotmob_id": pid,
                "name": info.get("name"),
                "team": info.get("teamName", ""),
                "position": info.get("position", ""),
            })
        
        time.sleep(0.3)  # Be respectful

    df = pd.DataFrame(player_records)
    path = os.path.join(RAW_DIR, "fotmob_players.csv")
    df.to_csv(path, index=False)
    print(f"\n[OK] {len(df)} player records saved to {path}")

    if not df.empty:
        print("\n--- Sample players ---")
        print(df[["name", "team", "position", "goals", "assists", "rating"]].head(20).to_string(index=False))

    return df


def fetch_match_details(match_id):
    """Fetch match details from FotMob."""
    # Try the _next/data approach
    try:
        r = requests.get("https://www.fotmob.com/", headers=HEADERS, timeout=15)
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(r.content, "html.parser")
        next_data = soup.find("script", {"id": "__NEXT_DATA__"})
        build_id = json.loads(next_data.string)["buildId"] if next_data else None

        if build_id:
            url = f"https://www.fotmob.com/_next/data/{build_id}/en/match/{match_id}.json?lng=en&id={match_id}"
            r2 = requests.get(url, headers=HEADERS, timeout=15)
            if r2.status_code == 200:
                return r2.json()
    except Exception:
        pass
    return None


def extract_lineup_players(match_data):
    """Extract player IDs from match lineup data."""
    players = []
    try:
        props = match_data.get("pageProps", {}).get("content", {})
        if isinstance(props, dict):
            lineups = props.get("lineup", {})
            if isinstance(lineups, dict):
                for side in ["home", "away"]:
                    team_data = lineups.get(side, {})
                    team_name = team_data.get("name", "")
                    for p in team_data.get("players", []):
                        players.append({
                            "id": p.get("id"),
                            "name": p.get("name"),
                            "position": p.get("position"),
                            "teamName": team_name,
                        })
    except Exception:
        pass
    return players


def extract_stat(player_data, stat_name):
    """Extract a specific stat from playerData response."""
    try:
        # Check statSeasons
        seasons = player_data.get("statSeasons", [])
        if seasons:
            first = seasons[0]
            stats_sections = first.get("firstSeasonStats", {}).get("statsSection", [])
            for section in stats_sections:
                for stat in section.get("stats", []):
                    if stat_name.lower() in stat.get("title", "").lower():
                        return stat.get("statValue") or stat.get("value")
        # Check mainLeague stats
        main = player_data.get("mainLeague", {})
        stats = main.get("stats", [])
        if isinstance(stats, list):
            for stat in stats:
                if stat_name.lower() in str(stat.get("title", "")).lower():
                    return stat.get("statValue") or stat.get("value")
    except Exception:
        pass
    return None


def extract_market_value(player_data):
    """Extract market value from playerData."""
    try:
        mv = player_data.get("marketValues", {})
        values = mv.get("values", [])
        if values:
            return values[-1].get("value")
    except Exception:
        pass
    return None


def extract_age(player_data):
    """Extract age from birthDate."""
    try:
        from datetime import datetime
        birth = player_data.get("birthDate", {}).get("utcTime", "")
        if birth:
            birth_date = datetime.fromisoformat(birth.replace("Z", "+00:00"))
            age = (datetime(2026, 6, 11) - birth_date).days / 365.25
            return int(age)
    except Exception:
        pass
    return None


if __name__ == "__main__":
    fetch_all_wc_data()
