# 🏆 World Cup 2026 Predictor & Simulation Engine

A machine learning–powered prediction system for the FIFA World Cup 2026. Combines 150+ years of international football data, real player ratings from FotMob, and an ensemble XGBoost model to simulate the tournament 10,000+ times and generate win probabilities for all 48 qualified teams.

## Features

- **Full 48-team tournament simulation** — 12 groups, Round of 32, knockout bracket with Monte Carlo simulation
- **Ensemble XGBoost match prediction (62.1% accuracy)** — combines 3-class classifier, two-stage decisive/draw model, and ELO probability prior
- **49,000+ international matches** — complete historical results from 1872 to 2026
- **1,292 player profiles** — squad data, match ratings, goals, assists, and market values for all 48 teams via FotMob API
- **ELO rating system** — custom ELO engine computed across all international matches since 1872
- **Updated FIFA rankings** — historical dataset (1992–2024) merged with June 11, 2026 rankings
- **Player-weighted team strength** — per-position aggregates (GK, DEF, MID, FWD) from real FotMob player ratings
- **Two-stage draw handling** — dedicated model for predicting draws vs decisive results, with threshold calibration
- **Competitive-only training** — friendlies filtered out, model trained on 13,620 competitive matches only
- **Sample weighting** — competitive matches and recent matches weighted higher via exponential decay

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
│   │   ├── fetch_international_results.py
│   │   ├── fetch_fifa_rankings.py
│   │   ├── fetch_fifa_rankings_2026.py
│   │   ├── fetch_fotmob_squads.py
│   │   └── fetch_fotmob_player_stats.py
│   ├── features/             # Feature engineering
│   │   ├── elo.py            # ELO rating system
│   │   ├── team_features.py  # Form, H2H, tournament history
│   │   └── player_features_fotmob.py  # Player strength aggregation
│   ├── models/
│   │   └── xgb_model.py      # XGBoost classifier + Poisson goal regressors
│   └── engine/
│       └── tournament.py     # Group stage + knockout simulator
├── train_model.py            # Base model training (v1, 58.2% accuracy)
├── train_model_v2.py         # Improved model (v2, advanced features)
├── train_model_v3.py         # Ensemble model (v3, 62.1% accuracy)
├── run_simulation.py         # Base simulation runner
├── run_simulation_v3.py      # v3 ensemble simulation runner
├── groups.json               # All 12 groups (A–L) with draw results
├── data_sources.json         # All API/dataset sources documented
└── requirements.txt
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# 1. Download all data
python src/data_collection/fetch_international_results.py
python src/data_collection/fetch_fifa_rankings.py
python src/data_collection/fetch_fifa_rankings_2026.py
python src/data_collection/fetch_fotmob_squads.py
python src/data_collection/fetch_fotmob_player_stats.py

# 2. Build features
python src/features/elo.py
python src/features/team_features.py
python src/features/player_features_fotmob.py

# 3. Train the ensemble model (v3)
python train_model_v3.py

# 4. Run 10,000 tournament simulations
python run_simulation_v3.py
```

## Model Details

### v3 Ensemble Architecture (62.1% accuracy)

| Component | Description |
|-----------|-------------|
| **Model A** | XGBoost 3-class classifier (home win / draw / away win) with tuned hyperparameters |
| **Model B** | Two-stage: Stage 1 predicts decisive vs draw, Stage 2 predicts home vs away |
| **ELO Prior** | Pure ELO expected score probability blended in at 20% weight |
| **Ensemble** | 50% Model A + 30% Model B + 20% ELO prior |
| **Draw Threshold** | If max probability < 0.37, predict draw (31% draw precision, up from 0%) |

### Training Configuration

- **Training data**: 13,620 competitive matches (friendlies excluded) since 2000
- **Sample weighting**: Match importance (friendly=1, qualifier=2, major tournament=3) × recency decay (half-life ~4 years)
- **Key features**: ELO expected score (19.5% importance), ELO difference (11.0%), FIFA rank difference, player rating difference, H2H record, attack/defense ratio, composite strength
- **Goal predictors**: XGBoost Poisson regression for expected home and away goals
- **Regularization**: L1 (α=0.5), L2 (λ=2.0), min_child_weight=5, gamma=0.2

### Feature Importance (Top 10)

| Rank | Feature | Importance |
|------|---------|-----------|
| 1 | elo_expected_away | 19.5% |
| 2 | elo_diff_adj | 11.0% |
| 3 | elo_expected_home | 10.3% |
| 4 | elo_diff | 9.2% |
| 5 | elo_confidence | 4.0% |
| 6 | fifa_rank_diff | 3.0% |
| 7 | h2h_avg_gd | 1.8% |
| 8 | h2h_win_pct | 1.8% |
| 9 | player_rating_away | 1.8% |
| 10 | player_rating_diff | 1.8% |

## Prediction Results (10,000 simulations — v3 model)

| Rank | Team | Win % | Final % | Semi % | QF % | R16 % |
|------|------|-------|---------|--------|------|-------|
| 1 | 🇦🇷 Argentina | 11.2% | 11.2% | 20.5% | 28.3% | 39.4% |
| 2 | 🇫🇷 France | 9.4% | 9.4% | 17.8% | 25.7% | 37.9% |
| 3 | 🇧🇷 Brazil | 9.1% | 9.1% | 15.3% | 24.2% | 44.2% |
| 4 | 🇪🇸 Spain | 8.3% | 8.3% | 12.7% | 22.7% | 43.1% |
| 5 | 🇲🇽 Mexico | 6.2% | 6.2% | 11.4% | 20.5% | 35.8% |
| 6 | 🇩🇪 Germany | 5.6% | 5.6% | 10.3% | 22.9% | 39.2% |
| 7 | 🇲🇦 Morocco | 5.3% | 5.3% | 9.1% | 16.9% | 31.4% |
| 8 | 🏴󠁧󠁢󠁥󠁮󠁧󠁿 England | 4.6% | 4.6% | 9.8% | 14.4% | 36.6% |
| 9 | 🇵🇹 Portugal | 3.8% | 3.8% | 8.3% | 13.6% | 31.8% |
| 10 | 🇳🇱 Netherlands | 3.5% | 3.5% | 6.6% | 15.3% | 27.2% |

## Tech Stack

- **Python 3.11+**
- **XGBoost** — gradient boosting for match prediction (3-class + two-stage + Poisson)
- **pandas / NumPy** — data processing and feature engineering
- **BeautifulSoup** — FotMob squad page scraping
- **requests** — FotMob API integration (playerData endpoint)
- **scikit-learn** — model evaluation and calibration

## License

MIT
