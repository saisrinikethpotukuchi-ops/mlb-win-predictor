"""Reproducible, chronological MLB regular-season win-prediction baseline."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
FEATURES = [
    f"{stat}_{window}_difference"
    for window in ("10", "30", "season")
    for stat in ("win_rate", "run_difference")
]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def download_season(year, refresh=False):
    """Cache a complete response and its provenance; retry transient failures."""
    path = ROOT / "data" / "raw" / f"schedule_{year}.json"
    metadata_path = path.with_suffix(".metadata.json")
    url = f"https://statsapi.mlb.com/api/v1/schedule?sportId=1&season={year}&gameType=R"
    if path.exists() and metadata_path.exists() and not refresh:
        return json.loads(path.read_text()), json.loads(metadata_path.read_text())
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "MLBStudentBacktest/1.0"})
            with urlopen(request, timeout=60) as response:
                raw = response.read()
            payload = json.loads(raw)
            if "dates" not in payload:
                raise ValueError(f"Unexpected schedule response for {year}")
            break
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    metadata = {
        "season": year,
        "url": url,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "download_sha256": hashlib.sha256(raw).hexdigest(),
    }
    write_json(path, payload)
    write_json(metadata_path, metadata)
    return payload, metadata


def clean_schedule(payload):
    """Count a game once and remove records with ambiguous outcome timing."""
    grouped = defaultdict(list)
    for day in payload["dates"]:
        for game in day["games"]:
            grouped[game["gamePk"]].append(game)
    audit = Counter()
    audit["schedule_rows"] = sum(len(items) for items in grouped.values())
    audit["unique_game_ids"] = len(grouped)
    audit["duplicate_rows"] = audit["schedule_rows"] - len(grouped)
    rows = []
    for game_id, versions in grouped.items():
        if any(any(key in game for key in ("resumeDate", "resumedFrom", "resumedFromDate"))
               for game in versions):
            audit["excluded_resumed_games"] += 1
            continue
        # 'Final' at abstract level also includes cancellations. Require a final
        # detailed state and an actual score for each team.
        final = [game for game in versions
                 if game["status"].get("detailedState") in ("Final", "Game Over", "Completed Early")
                 and all("score" in game["teams"][side] for side in ("home", "away"))]
        if not final:
            audit["excluded_without_completed_result"] += 1
            continue
        outcomes = {(g["teams"]["home"]["score"], g["teams"]["away"]["score"])
                    for g in final}
        if len(outcomes) != 1:
            raise ValueError(f"Conflicting final scores for game {game_id}")
        game = max(final, key=lambda g: g["gameDate"])
        home, away = game["teams"]["home"], game["teams"]["away"]
        if home["score"] == away["score"]:
            audit["excluded_ties"] += 1
            continue
        if game.get("gameType") != "R":
            audit["excluded_other_game_types"] += 1
            continue
        rows.append({
            "game_id": game_id,
            "season": int(game["season"]),
            "date": game.get("officialDate", game["gameDate"][:10]),
            "start_time_utc": game["gameDate"],
            "home_id": home["team"]["id"],
            "away_id": away["team"]["id"],
            "home_team": home["team"]["name"],
            "away_team": away["team"]["name"],
            "home_runs": home["score"],
            "away_runs": away["score"],
        })
    audit["retained_games"] = len(rows)
    return sorted(rows, key=lambda r: (r["date"], r["start_time_utc"], r["game_id"])), dict(audit)


def team_features(history):
    values = []
    for window in (10, 30, len(history)):
        recent = history[-window:]
        values.extend([np.mean([r[0] for r in recent]), np.mean([r[1] for r in recent])])
    return np.array(values, dtype=float)


def build_features(games, minimum_history=10):
    """Update history after every game on a date has been predicted."""
    history = defaultdict(list)
    days = defaultdict(list)
    for game in games:
        days[(game["season"], game["date"])].append(game)
    records = []
    for (season, game_date), daily_games in sorted(days.items()):
        pending = []
        for game in sorted(daily_games, key=lambda g: (g["start_time_utc"], g["game_id"])):
            home_history = history[(season, game["home_id"])]
            away_history = history[(season, game["away_id"])]
            home_win = int(game["home_runs"] > game["away_runs"])
            if min(len(home_history), len(away_history)) >= minimum_history:
                values = team_features(home_history) - team_features(away_history)
                record = dict(game)
                record.update(zip(FEATURES, values))
                record["home_win"] = home_win
                records.append(record)
            margin = game["home_runs"] - game["away_runs"]
            pending.extend([
                ((season, game["home_id"]), (home_win, margin)),
                ((season, game["away_id"]), (1 - home_win, -margin)),
            ])
        for key, result in pending:
            history[key].append(result)
    return pd.DataFrame(records)


def evaluate(labels, probabilities):
    choices = probabilities >= 0.5
    return {
        "games": int(len(labels)),
        "correct": int(np.sum(choices == labels)),
        "accuracy": float(accuracy_score(labels, choices)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "roc_auc": float(roc_auc_score(labels, probabilities)) if len(set(labels)) == 2 else None,
    }


def backtest(start_year=2022, test_year=2026, refresh=False):
    if start_year >= test_year:
        raise ValueError("Start year must be earlier than the test year.")
    games, audits, sources = [], {}, []
    for year in range(start_year, test_year + 1):
        print(f"Loading {year} regular-season games...", flush=True)
        payload, source = download_season(year, refresh)
        cleaned, audit = clean_schedule(payload)
        if not cleaned:
            raise ValueError(f"No completed games found for {year}.")
        games.extend(cleaned)
        audits[str(year)] = audit
        sources.append(source)
    data = build_features(games)
    if data.empty:
        raise ValueError("Insufficient history to construct features.")
    train = data[data["season"] < test_year].copy()
    test = data[data["season"] == test_year].copy()
    if train.empty or test.empty or train["home_win"].nunique() < 2:
        raise ValueError("Need training results for both classes and eligible test games.")
    # These model settings are fixed in advance; the test season is never used
    # to fit the scaler, select features, or choose model hyperparameters.
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    model.fit(train[FEATURES], train["home_win"])
    probabilities = model.predict_proba(test[FEATURES])[:, 1]
    home_prior = float(train["home_win"].mean())
    summary = {
        "model": "standardized logistic regression, C=1.0",
        "training_seasons": list(range(start_year, test_year)),
        "training_games": len(train),
        "test_season": test_year,
        "model_metrics": evaluate(test["home_win"].to_numpy(), probabilities),
        "home_baseline_metrics": evaluate(test["home_win"].to_numpy(), np.full(len(test), home_prior)),
        "training_home_win_probability": home_prior,
        "always_pick_home_accuracy": float(test["home_win"].mean()),
        "accuracy_target": 0.58,
        "features": FEATURES,
        "evaluation": "Fixed model; preceding dates only; 10-game warm-up per team per season; regular season",
        "audit": audits,
        "sources": sources,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "limitations": [
            "Historical replay using today's corrected final results, not archived live predictions.",
            "Prior official dates approximate information availability; exact game-end times are not fetched.",
            "All same-date results withheld, including doubleheader game one.",
            "Resumed games excluded from both history and evaluation.",
            "No pitcher, injury, lineup, Statcast, park, weather or news inputs in this baseline.",
            "A descriptive single-season backtest; 58% is an unachieved target unless measured accuracy reaches it.",
        ],
    }
    test["home_win_probability"] = probabilities
    test["predicted_winner"] = np.where(probabilities >= 0.5, test["home_team"], test["away_team"])
    test["actual_winner"] = np.where(test["home_win"] == 1, test["home_team"], test["away_team"])
    test["correct"] = test["predicted_winner"] == test["actual_winner"]
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    test.to_csv(output / f"predictions_{test_year}.csv", index=False)
    write_json(output / "metrics.json", summary)
    coefficient_table = pd.DataFrame({"feature": FEATURES, "coefficient": model[-1].coef_[0]})
    coefficient_table.to_csv(output / "coefficients.csv", index=False)
    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "test_season": test_year}, models / "baseline.joblib")
    print(json.dumps({key: summary[key] for key in
                      ("training_games", "model_metrics", "always_pick_home_accuracy")}, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=2022)
    parser.add_argument("--test-year", type=int, default=2026)
    parser.add_argument("--refresh", action="store_true", help="Download new API snapshots instead of reusing cache.")
    args = parser.parse_args()
    backtest(args.start_year, args.test_year, args.refresh)
