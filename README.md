# 🏆 World Cup 2026 Predictor & Simulation Engine

A machine learning–powered prediction system for the FIFA World Cup 2026. Combines 150+ years of international football data, real player ratings from FotMob, and XGBoost models to simulate the tournament 10,000+ times and generate win probabilities for all 48 qualified teams.

## Features

- **Full 48-team tournament simulation** — 12 groups, Round of 32, knockout bracket with Monte Carlo simulation
- **XGBoost match prediction model** — predicts match outcome (win/draw/loss) and expected goals using ELO ratings, FIFA rankings, team form, head-to-head history, and player quality
- **49,000+ international matches** — complete historical results from 1872 to 2026
- **1,292 player profiles** — squad data, match ratings, goals, assists, and market values for all 48 teams via FotMob API
- **ELO rating system** — custom ELO engine computed across all international matches since 1872
- **Updated FIFA rankings** — historical dataset (1992–2024) merged with June 11, 2026 rankings
- **Player-weighted team strength** — per-position aggregates (GK, DEF, MID, FWD) from real FotMob player ratings

## Data Sources

| Source | Data | Coverage |
|--------|------|----------|
| [martj42/international_results](https://github.com/martj42/international_results) | International match results | 49,477 matches (1872–2026) |
| [Dato-Futbol/fifa-ranking](https://github.com/Dato-Futbol/fifa-ranking) | FIFA World Rankings | 67,942 entries (1992–2026) |
| [FotMob](https://www.fotmob.com) | Player stats, ratings, market values, squads | 1,292 players, 48 teams |

## Architecture

```
worldcup-2026-data/
├── data/
│   ├── raw/                  # Downloaded datasets (CSV, JSON)
│   ├── processed/            # Engineered features (ELO, form, player strength)
│   ├── models/               # Trained XGBoost models (pickle)
│   └── predictions/          # Tournament simulation results
├── src/
│   ├── data_collection/      # Fetch scripts (FotMob API, GitHub datasets)
│   ├── features/             # ELO, team form, player strength engineering
│   ├── models/               # XGBoost classifier + Poisson goal regressors
│   └── engine/               # Group stage + knockout tournament simulator
├── train_model.py            # Optimized model training pipeline
├── run_simulation.py         # 10K Monte Carlo tournament simulation
├── groups.json               # All 12 groups (A–L) with draw results
└── requirements.txt
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# 1. Download all data (international matches, FIFA rankings, FotMob player stats)
python src/data_collection/fetch_international_results.py
python src/data_collection/fetch_fifa_rankings.py
python src/data_collection/fetch_fifa_rankings_2026.py
python src/data_collection/fetch_fotmob_squads.py
python src/data_collection/fetch_fotmob_player_stats.py

# 2. Build features (ELO ratings, team form, player strength)
python src/features/elo.py
python src/features/team_features.py
python src/features/player_features_fotmob.py

# 3. Train the XGBoost model
python train_model.py

# 4. Run 10,000 tournament simulations
python run_simulation.py
```

## Model Details

- **Outcome classifier**: XGBoost multi-class (home win / draw / away win)
- **Goal predictors**: XGBoost Poisson regression for expected home and away goals
- **Training data**: 25,367 matches since 2000
- **Key features**: ELO difference (22.8% importance), FIFA rank difference, player rating difference, team form, head-to-head record, home advantage
- **Accuracy**: 58.2% match outcome prediction

## Prediction Results (10,000 simulations)

| Rank | Team | Win Probability |
|------|------|----------------|
| 1 | Argentina | 17.2% |
| 2 | Spain | 13.5% |
| 3 | Brazil | 11.5% |
| 4 | France | 10.9% |
| 5 | Mexico | 7.2% |
| 6 | Germany | 4.9% |
| 7 | England | 4.2% |
| 8 | Portugal | 3.5% |

## Tech Stack

- **Python 3.11+**
- **XGBoost** — gradient boosting for match prediction
- **pandas / NumPy** — data processing
- **BeautifulSoup** — FotMob squad scraping
- **requests** — FotMob API integration

## License

MIT
