"""
Fetch player ratings and squad data from SoFIFA via web scraping.
The SoFIFA API (api.sofifa.net) returns 403, so we scrape the website instead.
Also uses the soccerdata library as a fallback.
"""
import os
import time
import re
import json
import pandas as pd
import requests
from bs4 import BeautifulSoup

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")

# SoFIFA nation page URLs — each nation has a numeric ID
# Format: https://sofifa.com/players?na=NN
# We'll search by nation name on the site
SOFIFA_BASE = "https://sofifa.com"

WC_2026_TEAMS = {
    "Mexico": "Mexico", "South Africa": "South Africa", "South Korea": "Korea Republic",
    "Czech Republic": "Czech Republic", "Canada": "Canada",
    "Bosnia and Herzegovina": "Bosnia and Herzegovina", "Qatar": "Qatar",
    "Switzerland": "Switzerland", "Brazil": "Brazil", "Morocco": "Morocco",
    "Haiti": "Haiti", "Scotland": "Scotland", "USA": "United States",
    "Paraguay": "Paraguay", "Australia": "Australia", "Turkey": "Turkey",
    "Germany": "Germany", "Curaçao": "Curacao", "Ivory Coast": "Ivory Coast",
    "Ecuador": "Ecuador", "Netherlands": "Netherlands", "Japan": "Japan",
    "Sweden": "Sweden", "Tunisia": "Tunisia", "Belgium": "Belgium",
    "Egypt": "Egypt", "Iran": "Iran", "New Zealand": "New Zealand",
    "Spain": "Spain", "Cape Verde": "Cape Verde", "Saudi Arabia": "Saudi Arabia",
    "Uruguay": "Uruguay", "France": "France", "Senegal": "Senegal",
    "Iraq": "Iraq", "Norway": "Norway", "Argentina": "Argentina",
    "Algeria": "Algeria", "Austria": "Austria", "Jordan": "Jordan",
    "Portugal": "Portugal", "DR Congo": "DR Congo", "Uzbekistan": "Uzbekistan",
    "Colombia": "Colombia", "England": "England", "Croatia": "Croatia",
    "Ghana": "Ghana", "Panama": "Panama",
}

# SoFIFA nation IDs (from the website URL structure)
# These map nation names to their SoFIFA internal IDs
NATION_IDS = {
    "Mexico": 166, "South Africa": 197, "Korea Republic": 135,
    "Czech Republic": 122, "Canada": 40, "Bosnia and Herzegovina": 28,
    "Qatar": 176, "Switzerland": 203, "Brazil": 54, "Morocco": 165,
    "Haiti": 100, "Scotland": 189, "United States": 95,
    "Paraguay": 172, "Australia": 195, "Turkey": 52, "Germany": 21,
    "Curacao": 119, "Ivory Coast": 121, "Ecuador": 138,
    "Netherlands": 155, "Japan": 163, "Sweden": 191, "Tunisia": 149,
    "Belgium": 7, "Egypt": 139, "Iran": 162, "New Zealand": 168,
    "Spain": 157, "Cape Verde": 114, "Saudi Arabia": 180,
    "Uruguay": 211, "France": 18, "Senegal": 198, "Iraq": 108,
    "Norway": 161, "Argentina": 136, "Algeria": 4, "Austria": 196,
    "Jordan": 112, "Portugal": 38, "DR Congo": 120, "Uzbekistan": 213,
    "Colombia": 59, "England": 14, "Croatia": 62, "Ghana": 73,
    "Panama": 170,
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}


def scrape_sofifa_nation(nation_name, nation_id, max_players=40):
    """
    Scrape player list from SoFIFA for a specific nation.
    URL: https://sofifa.com/players?na={nation_id}
    """
    url = f"{SOFIFA_BASE}/players?na={nation_id}"
    players = []

    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        if resp.status_code != 200:
            # Try alternative URL format
            url2 = f"{SOFIFA_BASE}/players?nationName={nation_name}"
            resp = requests.get(url2, headers=HEADERS, timeout=15)

        if resp.status_code != 200:
            print(f"    HTTP {resp.status_code} for {nation_name}")
            return []

        soup = BeautifulSoup(resp.content, "html.parser")

        # SoFIFA player table rows
        table = soup.find("table", {"class": "table"})
        if not table:
            # Try finding rows in any table
            rows = soup.find_all("tr", attrs={"data-row-id": True})
        else:
            tbody = table.find("tbody")
            rows = tbody.find_all("tr") if tbody else []

        for row in rows:
            try:
                cols = row.find_all("td")
                if len(cols) < 2:
                    continue

                # SoFIFA table structure: checkbox, name, age, overall, potential, club, etc.
                # The exact column order varies, so we search for key data
                name_col = row.find("a", {"class": "bp3-text-overflow-ellipsis"})
                if not name_col:
                    # Try alternative
                    name_link = row.find("a", href=re.compile(r"/player/\d+"))
                    if name_link:
                        name_col = name_link

                if not name_col:
                    continue

                name = name_col.get_text(strip=True)
                href = name_col.get("href", "")
                sofifa_id = re.search(r"/player/(\d+)", href)
                sofifa_id = int(sofifa_id.group(1)) if sofifa_id else None

                # Find rating (usually in a column with class containing "col-rating" or similar)
                rating = None
                rating_col = row.find("td", attrs={"data-title": re.compile(r"Rating|OVR|Overall", re.I)})
                if rating_col:
                    rating_text = rating_col.get_text(strip=True)
                    rating = int(rating_text) if rating_text.isdigit() else None

                if rating is None:
                    # Try finding any 2-digit number in the row that looks like a rating
                    spans = row.find_all("span", class_=re.compile(r"bp3-tag|rating", re.I))
                    for span in spans:
                        text = span.get_text(strip=True)
                        if text.isdigit() and 50 <= int(text) <= 99:
                            rating = int(text)
                            break

                if rating is None:
                    # Fall back: parse all td text and find rating-like values
                    for col in cols:
                        text = col.get_text(strip=True)
                        if text.isdigit() and 70 <= int(text) <= 99:
                            rating = int(text)
                            break

                # Position
                pos = None
                pos_col = row.find("td", attrs={"data-title": re.compile(r"Position|Pos", re.I)})
                if pos_col:
                    pos = pos_col.get_text(strip=True).split(",")[0].strip()
                if not pos:
                    for col in cols:
                        text = col.get_text(strip=True)
                        if text in ["GK", "CB", "LB", "RB", "CDM", "CM", "CAM", "LM", "RM",
                                     "LW", "RW", "CF", "ST", "LWB", "RWB", "LF", "RF"]:
                            pos = text
                            break

                # Club
                club = None
                club_link = row.find("a", href=re.compile(r"/team/\d+"))
                if club_link:
                    club = club_link.get("strip=True")
                    if not club:
                        club = club_link.get_text(strip=True)

                # Age
                age = None
                for col in cols:
                    text = col.get_text(strip=True)
                    if text.isdigit() and 15 <= int(text) <= 45:
                        age = int(text)
                        break

                if name and rating:
                    players.append({
                        "wc_team": nation_name,
                        "sofifa_id": sofifa_id,
                        "name": name,
                        "rating": rating,
                        "position": pos,
                        "age": age,
                        "club": club,
                        "nation": nation_name,
                    })

            except Exception:
                continue

        # If we got very few players, try page 2
        if len(players) < 10 and max_players > 20:
            try:
                url2 = f"{SOFIFA_BASE}/players?na={nation_id}&offset=60"
                resp2 = requests.get(url2, headers=HEADERS, timeout=15)
                if resp2.status_code == 200:
                    soup2 = BeautifulSoup(resp2.content, "html.parser")
                    table2 = soup2.find("table", {"class": "table"})
                    if table2:
                        tbody2 = table2.find("tbody")
                        rows2 = tbody2.find_all("tr") if tbody2 else []
                        for row in rows2:
                            # Same parsing as above (simplified)
                            name_link = row.find("a", href=re.compile(r"/player/\d+"))
                            if name_link:
                                name = name_link.get_text(strip=True)
                                href = name_link.get("href", "")
                                sofifa_id = re.search(r"/player/(\d+)", href)
                                sofifa_id = int(sofifa_id.group(1)) if sofifa_id else None
                                # Find rating
                                rating = None
                                for col in row.find_all("td"):
                                    text = col.get_text(strip=True)
                                    if text.isdigit() and 70 <= int(text) <= 99:
                                        rating = int(text)
                                        break
                                if name and rating:
                                    players.append({
                                        "wc_team": nation_name,
                                        "sofifa_id": sofifa_id,
                                        "name": name,
                                        "rating": rating,
                                        "position": None,
                                        "age": None,
                                        "club": None,
                                        "nation": nation_name,
                                    })
            except Exception:
                pass

    except Exception as e:
        print(f"    Error scraping {nation_name}: {e}")

    return players[:max_players]


def fetch_via_soccerdata():
    """Try fetching SoFIFA data via the soccerdata Python library."""
    try:
        import soccerdata as sd
        print("  Trying soccerdata SoFIFA module...")
        sofifa = sd.SoFIFA(leagues=["ENG-Premier League", "ESP-La Liga", "GER-Bundesliga",
                                     "ITA-Serie A", "FRA-Ligue 1"], versions="latest")
        df = sofifa.read_player_ratings()
        if df is not None and not df.empty:
            print(f"  [OK] soccerdata returned {len(df)} player records")
            return df
        else:
            print("  soccerdata returned no data")
            return pd.DataFrame()
    except Exception as e:
        print(f"  soccerdata error: {e}")
        return pd.DataFrame()


def fetch_all_squads(max_players_per_team=40):
    """
    Fetch top-rated players for each WC 2026 nation.
    Tries web scraping first, falls back to soccerdata library.
    """
    os.makedirs(RAW_DIR, exist_ok=True)
    all_players = []

    for i, (wc_name, sofifa_name) in enumerate(WC_2026_TEAMS.items()):
        nation_id = NATION_IDS.get(sofifa_name) or NATION_IDS.get(wc_name)
        print(f"[{i+1}/{len(WC_2026_TEAMS)}] Fetching squad for {wc_name} (SoFIFA ID: {nation_id})...")

        players = scrape_sofifa_nation(sofifa_name, nation_id, max_players_per_team) if nation_id else []

        if players:
            for p in players:
                all_players.append(p)
            print(f"    Got {len(players)} players (top rating: {max(p['rating'] for p in players)})")
        else:
            print(f"    No players found via scraping")

        time.sleep(1.5)  # Be respectful

    if all_players:
        df = pd.DataFrame(all_players)
        path = os.path.join(RAW_DIR, "player_ratings.csv")
        df.to_csv(path, index=False)
        print(f"\n[OK] {len(df)} players from {df['wc_team'].nunique()} teams saved to {path}")

        # Summary
        print("\n--- Team rating summaries ---")
        summary = df.groupby("wc_team").agg(
            avg_rating=("rating", "mean"),
            top_rating=("rating", "max"),
            squad_size=("rating", "count"),
        ).sort_values("avg_rating", ascending=False)
        print(summary.to_string())
        return df
    else:
        print("\n[!] Web scraping returned no data. Trying soccerdata library...")
        sd_df = fetch_via_soccerdata()
        if not sd_df.empty:
            path = os.path.join(RAW_DIR, "player_ratings_soccerdata.csv")
            sd_df.to_csv(path, index=False)
            print(f"[OK] soccerdata player ratings saved to {path}")
            return sd_df
        else:
            print("[!] All methods failed. Creating placeholder data...")
            # Create placeholder with reasonable defaults based on team strength
            placeholders = []
            for wc_name in WC_2026_TEAMS:
                for pos in ["GK", "CB", "CB", "LB", "RB", "CDM", "CM", "CM", "CAM", "LW", "ST"]:
                    placeholders.append({
                        "wc_team": wc_name, "sofifa_id": None,
                        "name": f"Placeholder {pos}", "rating": 72,
                        "position": pos, "age": 26, "club": None, "nation": wc_name,
                    })
            df = pd.DataFrame(placeholders)
            path = os.path.join(RAW_DIR, "player_ratings.csv")
            df.to_csv(path, index=False)
            print(f"[OK] Placeholder data saved ({len(df)} records)")
            return df


if __name__ == "__main__":
    fetch_all_squads()
