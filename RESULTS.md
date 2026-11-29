# Measured baseline results

The included run trained on 2022–2025 and evaluated eligible 2026 regular-season games. It uses six rolling team-result features and fixed logistic regression settings.

| Measure | Result |
| --- | --- |
| Training games | 9,075 |
| Test games | 2,276 |
| Correct winner selections | 1,245 |
| Model accuracy | 54.70% |
| Always select home accuracy | 52.72% |
| Accuracy difference | 1.98 percentage points |
| Model log loss | 0.68781 |
| Constant home-prior baseline log loss | 0.69167 |
| Model Brier score | 0.24730 |
| Model ROC AUC | 0.55345 |
| Development accuracy target | 58% |

The initial exploratory script counted repeated schedule entries and reported 54.6% accuracy across 2,278 games. This package supersedes that result by deduplicating game IDs, excluding resumed games, and requiring completed results. Its corrected result is 54.70% across 2,276 games.

## Cleaning audit

| Season | Schedule rows | Unique IDs | Duplicate rows | Resumed excluded | Without completed result | Retained games |
| --- | --- | --- | --- | --- | --- | --- |
| 2022 | 2479 | 2430 | 49 | 1 | 0 | 2429 |
| 2023 | 2476 | 2430 | 46 | 7 | 0 | 2423 |
| 2024 | 2469 | 2430 | 39 | 3 | 1 | 2426 |
| 2025 | 2464 | 2430 | 34 | 4 | 0 | 2426 |
| 2026 | 2459 | 2430 | 29 | 1 | 1 | 2428 |

Retained games include warm-up games used to build team history. Evaluated games require both teams to have at least 10 earlier retained games in the season. Same-date results are withheld. These choices explain why evaluated totals are below the season schedule total.

This result is a historical replay using current final-score records. Pitcher, injury, lineup, Statcast, park, weather, and news features remain future work. There is no live deployment. See the README for information-timing limitations.

The complete per-game predictions are in `results/predictions_2026.csv`. Download timestamps and SHA-256 fingerprints are in `results/metrics.json`. Raw API caches are generated locally by the first run and excluded from the distribution. A new API snapshot can contain corrections.

## Resume wording after you review and understand the implementation

- Evaluated a Python logistic regression model on **2,276 MLB games from 2026**, achieving **54.7% accuracy** using rolling team performance and **9,075 training games** from 2022–2025.
- Implemented chronological feature generation and compared results with a home-team baseline, with tests for duplicate records and future-result leakage.

Use implementation claims that reflect your own contributions after reviewing, adapting, and understanding this provided scaffold. The 58% figure is a target.
