"""
Tournament engine: simulate the full World Cup 2026.
- Group stage: 12 groups of 4, round-robin
- Knockout: Round of 32 -> R16 -> QF -> SF -> Final
- Monte Carlo: run thousands of simulations for probability per team
"""
import os
import json
import random
import numpy as np
import pandas as pd
from collections import defaultdict
from tqdm import tqdm

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")
RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")
PREDICTIONS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "predictions")


class GroupStage:
    """Simulate a single group of 4 teams (round-robin)."""

    def __init__(self, group_id, teams):
        self.group_id = group_id
        self.teams = teams  # list of 4 team names
        self.standings = {t: {"points": 0, "gf": 0, "ga": 0, "gd": 0, "wins": 0, "draws": 0, "losses": 0, "played": 0} for t in teams}

    def play(self, predict_fn):
        """
        Play all 6 group matches using predict_fn.
        predict_fn(home, away) -> {home_win_prob, draw_prob, away_win_prob, expected_home_goals, expected_away_goals}
        """
        # All pairings in a group of 4
        pairings = [
            (self.teams[0], self.teams[1]),
            (self.teams[2], self.teams[3]),
            (self.teams[0], self.teams[2]),
            (self.teams[1], self.teams[3]),
            (self.teams[0], self.teams[3]),
            (self.teams[1], self.teams[2]),
        ]

        for home, away in pairings:
            pred = predict_fn(home, away)
            # Sample outcome from probabilities
            r = random.random()
            if r < pred["home_win_prob"]:
                home_goals, away_goals = self._sample_scoreline(pred["expected_home_goals"], pred["expected_away_goals"], home_win=True)
            elif r < pred["home_win_prob"] + pred["draw_prob"]:
                home_goals, away_goals = self._sample_scoreline(pred["expected_home_goals"], pred["expected_away_goals"], draw=True)
            else:
                home_goals, away_goals = self._sample_scoreline(pred["expected_home_goals"], pred["expected_away_goals"], away_win=True)

            self._update_standings(home, away, home_goals, away_goals)

    def _sample_scoreline(self, exp_h, exp_a, home_win=False, draw=False, away_win=False):
        """Sample a realistic scoreline from expected goals."""
        # Use Poisson sampling around expected goals
        h = max(0, int(np.random.poisson(max(0.1, exp_h))))
        a = max(0, int(np.random.poisson(max(0.1, exp_a))))

        # Enforce outcome constraint
        if home_win and h <= a:
            a = max(0, h - 1)
        elif away_win and a <= h:
            h = max(0, a - 1)
        elif draw:
            a = h

        return h, a

    def _update_standings(self, home, away, hg, ag):
        s = self.standings
        s[home]["played"] += 1
        s[away]["played"] += 1
        s[home]["gf"] += hg
        s[home]["ga"] += ag
        s[away]["gf"] += ag
        s[away]["ga"] += hg

        if hg > ag:
            s[home]["points"] += 3
            s[home]["wins"] += 1
            s[away]["losses"] += 1
        elif hg == ag:
            s[home]["points"] += 1
            s[away]["points"] += 1
            s[home]["draws"] += 1
            s[away]["draws"] += 1
        else:
            s[away]["points"] += 3
            s[away]["wins"] += 1
            s[home]["losses"] += 1

        s[home]["gd"] = s[home]["gf"] - s[home]["ga"]
        s[away]["gd"] = s[away]["gf"] - s[away]["ga"]

    def get_standings(self):
        """Return sorted standings (by points, GD, GF)."""
        sorted_teams = sorted(self.teams, key=lambda t: (
            self.standings[t]["points"],
            self.standings[t]["gd"],
            self.standings[t]["gf"],
        ), reverse=True)
        return [(t, self.standings[t]) for t in sorted_teams]


class KnockoutStage:
    """Simulate single-elimination knockout matches."""

    @staticmethod
    def play_match(home, away, predict_fn):
        """Play a knockout match. Draw -> extra time -> penalties."""
        pred = predict_fn(home, away)
        r = random.random()

        if r < pred["home_win_prob"]:
            return home, _sample_knockout_score(pred["expected_home_goals"], pred["expected_away_goals"], winner="home")
        elif r < pred["home_win_prob"] + pred["draw_prob"]:
            # Draw -> go to penalties (50/50)
            winner = home if random.random() < 0.5 else away
            return winner, {"score": "draw", "penalties": True, "winner": winner}
        else:
            return away, _sample_knockout_score(pred["expected_home_goals"], pred["expected_away_goals"], winner="away")

    @staticmethod
    def run_bracket(round_of_32, predict_fn):
        """
        Run the full knockout bracket from Round of 32.
        round_of_32: list of (home, away) tuples (32 teams -> 16 matches)
        Returns: {winner, runner_up, semifinalists, quarterfinalists, round_of_16}
        """
        current_round = round_of_32
        results = {"round_of_32": [], "round_of_16": [], "quarterfinals": [], "semifinals": [], "final": {}}

        # Round of 32 -> 16
        winners = []
        for home, away in current_round:
            winner, detail = KnockoutStage.play_match(home, away, predict_fn)
            winners.append(winner)
            results["round_of_32"].append({"home": home, "away": away, "winner": winner, "detail": detail})

        # Round of 16 -> 8
        r16_pairs = [(winners[i], winners[i+1]) for i in range(0, 16, 2)]
        winners = []
        for home, away in r16_pairs:
            winner, detail = KnockoutStage.play_match(home, away, predict_fn)
            winners.append(winner)
            results["round_of_16"].append({"home": home, "away": away, "winner": winner, "detail": detail})

        # Quarterfinals -> 4
        qf_pairs = [(winners[i], winners[i+1]) for i in range(0, 8, 2)]
        winners = []
        for home, away in qf_pairs:
            winner, detail = KnockoutStage.play_match(home, away, predict_fn)
            winners.append(winner)
            results["quarterfinals"].append({"home": home, "away": away, "winner": winner, "detail": detail})

        # Semifinals -> 2
        sf_pairs = [(winners[0], winners[1]), (winners[2], winners[3])]
        finalists = []
        semifinalists = [w for pair in sf_pairs for w in pair]
        for home, away in sf_pairs:
            winner, detail = KnockoutStage.play_match(home, away, predict_fn)
            finalists.append(winner)
            loser = away if winner == home else home
            results["semifinals"].append({"home": home, "away": away, "winner": winner, "loser": loser, "detail": detail})

        # Final
        home, away = finalists[0], finalists[1]
        winner, detail = KnockoutStage.play_match(home, away, predict_fn)
        loser = away if winner == home else home
        results["final"] = {"home": home, "away": away, "winner": winner, "runner_up": loser, "detail": detail}

        return results


def _sample_knockout_score(exp_h, exp_a, winner="home"):
    """Sample a knockout scoreline (no draws allowed)."""
    h = max(0, int(np.random.poisson(max(0.1, exp_h))))
    a = max(0, int(np.random.poisson(max(0.1, exp_a))))
    if winner == "home" and h <= a:
        a = max(0, h - 1)
    elif winner == "away" and a <= h:
        h = max(0, a - 1)
    return {"home_goals": h, "away_goals": a}


class WorldCupSimulator:
    """Full World Cup 2026 Monte Carlo simulator."""

    def __init__(self, groups_config, predict_fn):
        """
        groups_config: dict mapping group_id -> list of 4 team names
        predict_fn: function(home, away) -> prediction dict
        """
        self.groups_config = groups_config
        self.predict_fn = predict_fn

    def simulate_once(self):
        """Simulate one complete tournament. Returns full results."""
        # 1. Group stage
        groups = {}
        all_third_places = []

        for gid, teams in self.groups_config.items():
            gs = GroupStage(gid, teams)
            gs.play(self.predict_fn)
            standings = gs.get_standings()
            groups[gid] = {
                "standings": [(t, dict(s)) for t, s in standings],
                "top1": standings[0][0],
                "top2": standings[1][0],
                "third": standings[2][0],
            }
            all_third_places.append((gid, standings[2][0], standings[2][1]))

        # 2. Select 8 best third-placed teams
        # Sort by points, then GD, then GF
        all_third_places.sort(key=lambda x: (x[2]["points"], x[2]["gd"], x[2]["gf"]), reverse=True)
        best_thirds = [x[1] for x in all_third_places[:8]]

        # 3. Build Round of 32 bracket
        # This is simplified — actual FIFA bracket depends on which third-placed teams advance
        # We'll use a standard mapping
        r32 = self._build_r32_bracket(groups, best_thirds)

        # 4. Knockout stage
        knockout = KnockoutStage.run_bracket(r32, self.predict_fn)

        return {
            "groups": groups,
            "best_thirds": best_thirds,
            "round_of_32": r32,
            "knockout": knockout,
            "winner": knockout["final"]["winner"],
            "runner_up": knockout["final"]["runner_up"],
            "semifinalists": [m["winner"] for m in knockout["semifinals"]] + [m["loser"] for m in knockout["semifinals"]],
        }

    def _build_r32_bracket(self, groups, best_thirds):
        """
        Build the Round of 32 bracket.
        Simplified: 1st and 2nd from each group + 8 best third-placed teams.
        Seeding: group winners vs runners-up/thirds based on a predetermined pattern.
        """
        matches = []
        # Get all group winners and runners-up
        winners = [groups[g]["top1"] for g in sorted(groups.keys())]
        runners = [groups[g]["top2"] for g in sorted(groups.keys())]

        # Interleave: winner of group A vs runner of group B, etc.
        # This is a simplified bracket — the real FIFA bracket is more complex
        # For 12 groups -> 12 winners + 12 runners + 8 thirds = 32 teams
        # 16 matches in R32

        # Pair winners with runners/thirds
        for i in range(12):
            opponent = runners[(i + 1) % 12]
            matches.append((winners[i], opponent))

        # Remaining 4 runners + 8 thirds = 12 teams -> but we need only 4 more matches (8 teams)
        # Actually: 12 winners + 12 runners = 24, + 8 thirds = 32 -> 16 matches
        # We made 12 matches above, need 4 more
        remaining_runners = [runners[i] for i in range(12) if i != [(j+1) % 12 for j in range(12)].index(i) if i not in range(12)]
        # Simplified: just pair up remaining
        pool = remaining_runners + best_thirds
        for i in range(0, len(pool) - 1, 2):
            if i + 1 < len(pool):
                matches.append((pool[i], pool[i+1]))

        # Ensure we have exactly 16 matches
        while len(matches) < 16:
            matches.append(("TBD", "TBD"))

        return matches[:16]

    def run_monte_carlo(self, n_simulations=10000):
        """
        Run N full tournament simulations.
        Returns: probability stats per team.
        """
        stats = defaultdict(lambda: {
            "group_advance": 0, "round_of_16": 0, "quarterfinals": 0,
            "semifinals": 0, "final": 0, "winner": 0,
        })

        for _ in tqdm(range(n_simulations), desc="Simulating tournaments"):
            result = self.simulate_once()

            # Track group advancement
            for g in result["groups"].values():
                stats[g["top1"]]["group_advance"] += 1
                stats[g["top2"]]["group_advance"] += 1
            for t in result["best_thirds"]:
                stats[t]["group_advance"] += 1

            # Track knockout rounds
            for m in result["knockout"]["round_of_16"]:
                stats[m["winner"]]["round_of_16"] += 1
            for m in result["knockout"]["quarterfinals"]:
                stats[m["winner"]]["quarterfinals"] += 1
            for m in result["knockout"]["semifinals"]:
                stats[m["winner"]]["semifinals"] += 1
            stats[result["knockout"]["final"]["winner"]]["final"] += 1
            stats[result["knockout"]["final"]["winner"]]["winner"] += 1

        # Convert to probabilities
        for team in stats:
            for key in stats[team]:
                stats[team][key] /= n_simulations

        return dict(stats)


def load_groups():
    """Load group configuration from JSON."""
    path = os.path.join(os.path.dirname(__file__), "..", "..", "groups.json")
    with open(path) as f:
        data = json.load(f)

    groups = {}
    name_map = {
        "Türkiye": "Turkey", "Czech Republic": "Czech Republic", "Côte d'Ivoire": "Ivory Coast",
        "Cape Verde": "Cape Verde", "DR Congo": "DR Congo",
    }
    for gid, gdata in data["groups"].items():
        teams = []
        for t in gdata["teams"]:
            name = t["team"]
            teams.append(name_map.get(name, name))
        groups[gid] = teams
    return groups


if __name__ == "__main__":
    groups = load_groups()
    print("World Cup 2026 Groups:")
    for gid, teams in groups.items():
        print(f"  Group {gid}: {', '.join(teams)}")

    # Test with a dummy predict function
    def dummy_predict(home, away):
        return {"home_win_prob": 0.4, "draw_prob": 0.3, "away_win_prob": 0.3, "expected_home_goals": 1.5, "expected_away_goals": 1.2}

    sim = WorldCupSimulator(groups, dummy_predict)
    print("\nRunning 100 test simulations...")
    stats = sim.run_monte_carlo(n_simulations=100)

    # Show top teams
    results = sorted(stats.items(), key=lambda x: x[1]["winner"], reverse=True)
    print("\n--- Win probability (100 sims) ---")
    for team, s in results[:15]:
        print(f"  {team:30s} Win: {s['winner']:.1%}  Final: {s['final']:.1%}  SF: {s['semifinals']:.1%}  QF: {s['quarterfinals']:.1%}")
