# MLB Game Win Predictor

A Python portfolio project that replays historical MLB games and estimates the probability of a home-team win using pregame team performance.

The working version is a results-based logistic regression baseline. It downloads regular-season schedules and scores from the MLB Stats API, trains on 2022–2025, and evaluates eligible 2026 games. A 58% accuracy figure is a development target. See `results/metrics.json` and `RESULTS.md` for measured results.

## Setup on Windows with VS Code

Install Python 3.12 from https://www.python.org/downloads/ and VS Code from https://code.visualstudio.com/. Extract this project, open the `mlb-win-predictor` folder in VS Code, and open Terminal → New Terminal. Run the following in PowerShell from the project folder.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe predictor.py
```

The commands use the virtual environment directly, so PowerShell activation settings are irrelevant. Select `.venv\Scripts\python.exe` in VS Code's Python interpreter picker if you want to run scripts with its editor controls.

For macOS, Linux, or WSL, use Python 3.11 or newer.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python predictor.py
```

The first run needs internet access and downloads five season schedules. No API key is used. Later runs reuse the local cache. Dependencies are pinned to the versions used for the included results.

## Files

| File | Purpose |
| --- | --- |
| `predictor.py` | Download, clean, generate features, fit the model, and evaluate |
| `requirements.txt` | Python dependencies |
| `tests/test_predictor.py` | Tests for duplicate games, cancellations, resumed games, and feature timing |
| `results/metrics.json` | Accuracy, log loss, Brier score, AUC, data audits, and source metadata |
| `results/predictions_2026.csv` | Every evaluated game, its inputs, probability, choice, and result |
| `results/coefficients.csv` | Model coefficients for standardized features |
| `RESULTS.md` | Human-readable measured results |
| `EXPANDED_MODEL.md` | Specification for pitcher, injury, Statcast, weather, and other future features |
| `.gitignore` | Keeps environments, cached source data, and trained models out of Git |

Running the script creates `data/raw/` for cached API responses and `models/baseline.joblib` for the trained model. Those files can be regenerated with the commands above. Only load joblib model files you trust, since deserialization can execute code.

## How the model works

1. Fetch regular-season games for each selected year.
2. Group records by MLB game ID. Postponements can cause repeated schedule entries. Count each game once and require a completed result with scores.
3. Exclude games resumed on a later date because schedule-only records do not establish precisely when their result became available.
4. Before processing a day's results, calculate each team's win rate and average run differential over its preceding 10 games, preceding 30 games, and season to date. Subtract away-team values from home-team values to produce six numerical inputs.
5. Begin evaluating a matchup after both teams have at least 10 retained games that season. Early games still contribute to later history. The 30-game window uses available history when fewer than 30 games have been played.
6. Fit a standard scaler and logistic regression using training seasons only. The label is 1 for a home win and 0 for an away win. The model has an intercept that can capture a general home advantage.
7. Freeze the fitted model and replay the test season in date order. Team statistics update after each date, while the model weights remain fixed. A probability of at least 0.50 selects the home team.
8. Save predictions and compare them with actual winners. Compare accuracy with always selecting the home team. For probability metrics, use the training seasons' home-win frequency as a constant baseline probability.

Example input interpretation: if the home team won 7 of its previous 10 games and the away team won 4, the recent win-rate difference is 0.30. If their average run differentials were +1.2 and −0.4, the run-difference feature is 1.6. The fitted weights combine those signals with the longer windows to estimate the home-win probability.

The six columns in `FEATURES` are the only model inputs. Scores in the exported prediction CSV are outcomes for auditing and are excluded from model fitting.

## Evaluation and limitations

Accuracy is correct winner choices divided by evaluated games. Log loss penalizes confident incorrect probabilities. Brier score measures squared probability error. Lower log loss and Brier score are better. AUC measures how well probabilities rank home wins above home losses.

The implementation uses preceding official dates as an approximation of pregame information availability. It withholds all same-date results, including the first game of a doubleheader. It does not fetch exact completion timestamps for games running past midnight. Historical scores are downloaded as they appear today, including any later corrections. This is a retrospective backtest, and the included predictions were generated after the games occurred.

The baseline has no individual player, starting pitcher, injury, lineup, Statcast, stadium, weather, travel, or news features. The expanded model described in `EXPANDED_MODEL.md` requires additional dated datasets and implementation. Accuracy can change after those features are added. More historical seasons and more inputs do not guarantee an improvement.

Repeatedly adjusting the model after inspecting 2026 results makes 2026 development data. For further work, select features using earlier chronological validation seasons and preserve a fresh future period for final evaluation.

## Other runs

```powershell
.\.venv\Scripts\python.exe predictor.py --start-year 2018 --test-year 2025
.\.venv\Scripts\python.exe predictor.py --refresh
```

The first command trains on 2018–2024 and tests 2025. The second refetches current API responses for the default years. Each run overwrites `metrics.json`, `coefficients.csv`, and the model file. Prediction filenames include their test year. Copy a run's outputs elsewhere before running a different experiment if you want to retain them. Cached snapshots preserve repeatability locally. A fresh download can reflect upstream corrections.

## Put this project on GitHub

1. Sign in to https://github.com/ and create a new repository named `mlb-win-predictor`. Choose Public if you want hiring managers to inspect it. Leave the initialization boxes for README, .gitignore, and license unchecked because this folder already has the first two.
2. Install Git from https://git-scm.com/downloads if necessary. Restart the VS Code terminal afterward.
3. In the extracted project folder, run the commands below. Replace `YOUR_USERNAME` with your GitHub username.

```powershell
git init
git add .
git status
git commit -m "Add MLB win prediction baseline and chronological backtest"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/mlb-win-predictor.git
git push -u origin main
```

Authenticate in the browser if Git prompts you. In `git status`, confirm the source files, README, tests, and result summaries are staged. The `.venv`, `data`, and `models` folders are excluded automatically.

If Git asks for your author identity, set it once before committing. Use the commit email or private noreply email shown in your GitHub email settings.

```powershell
git config --global user.name "Sai Sriniketh Potukuchi"
git config --global user.email "YOUR_GITHUB_COMMIT_EMAIL"
```

For future updates, run the tests and backtest, refresh the results summary if needed, then run `git add .`, `git commit -m "Describe your change"`, and `git push`.

Open the repository URL to verify the README and results appear. Add that URL to your resume and pin the repository on your GitHub profile. Describe your own contributions accurately, and be ready to explain feature timing, model training, and the evaluation limits. Review and extend this scaffold before presenting it as an independent implementation.

## Sources

- MLB schedule endpoint example: https://statsapi.mlb.com/api/v1/schedule?sportId=1&season=2026&gameType=R
- Baseball Savant CSV definitions: https://baseballsavant.mlb.com/csv-docs
- pybaseball Statcast documentation: https://github.com/jldbc/pybaseball/blob/master/docs/statcast.md
- Open-Meteo historical forecast documentation: https://open-meteo.com/en/docs/historical-forecast-api

API availability and formats can change. The repository's source metadata records retrieval times and download hashes. Review providers' terms before redistributing their raw data or operating a public service.
