# Expanded model specification

This document describes the requested next version. These features are not implemented in the baseline.

## Prediction time and feature records

Choose a fixed cutoff, such as 30 minutes before scheduled first pitch. Every input needs a game ID, the value, a source, and the time at which the information became publicly available. Require that availability time to be earlier than the cutoff. A retrospective lineup inferred from a final box score cannot by itself establish what was known before the game.

Store final results separately as evaluation labels. Join feature records by MLB game ID and stable player/team IDs. Deduplicate postponed games and handle rescheduled start times explicitly. Missing data should remain identifiable, with imputers fitted only on training seasons.

## Requested inputs and implementation requirements

| Group | Candidate features | Historical data requirements |
| --- | --- | --- |
| Starting pitcher | K%, BB%, ERA/FIP, innings, days of rest, velocity change, pitch mix | Previous appearances and starter announcements available before the cutoff |
| Batting | Runs, OBP, SLG, OPS, wOBA, hard-hit rate, exit velocity | Prior game/plate-appearance records and rolling calculations |
| Droughts | Last 5/10/20-game hitting and scoring, season-relative changes | Previous results with smoothing to reduce small-sample noise |
| Batter–pitcher matchups | Prior encounters, platoon splits, batter performance by pitch type, pitcher repertoire | Prior plate appearances and pitches; stabilize rare matchups with broader player averages |
| Lineups and injuries | Expected batting-order strength, unavailable players, replacement quality | Timestamped lineup announcements, injury reports, and transactions |
| Bullpen | Reliever workload over 1/3/7 days, quality of available relievers | Prior appearances plus dated availability records |
| Ballpark | Park run/home-run factors, dimensions, altitude, roof status | Factors computed from earlier seasons/games and roof information available at cutoff |
| Weather | Temperature, humidity, wind toward/out of the field, precipitation forecast | Forecast runs issued before cutoff and stadium coordinates/orientation |
| Schedule | Rest, travel distance, time-zone change, doubleheader status | Schedule history as known at cutoff |
| Defense | Errors, defensive efficiency, fielding measures | Prior games only, with consistent definitions across seasons |
| Outside events | Confirmed absence, suspension, managerial change | Timestamped credible reports with a defined coding rule |

Baseball Savant supplies pitch-level Statcast data, and pybaseball can download it by date. Use small date batches, cache results, and check missingness. Current season totals must be recalculated from preceding events for each prediction date.

Weather requires archived forecast runs rather than observed game-time weather. Open-Meteo's Single Runs or Previous Runs products can support an issue-time-aware selection. A historical weather series alone does not prove that those conditions were forecast before the game. Wind direction should be transformed relative to stadium orientation, with roof status accounted for.

Injury and news coverage is a separate ingestion task. A modern player roster or today's injured list cannot reconstruct historical pregame availability. Some archives may require paid access. Use documented missing indicators when records are incomplete, and avoid subjective guesses about personal events or motivation.

## Model selection

Start with logistic regression, then compare a gradient-boosted tree model. Use chronological training/validation splits, for example training through 2023 and validating on 2024, then training through 2024 and validating on 2025. Fit scaling, imputers, encoders, and probability calibration inside the training portions.

Add feature groups incrementally and compare validation log loss, calibration, accuracy, and coverage. Retain a group only when it contributes consistently. Evaluate the final locked model on a previously unused period. The existing 2026 baseline result has already been inspected, which should be disclosed for subsequent experiments.

Report the number of eligible games, missing-feature exclusions, prediction cutoff, correct predictions, baseline performance, and uncertainty. Day- or series-level bootstrap intervals can account for dependence between closely related games better than treating every game as fully independent. The 58% target should remain labeled as a target until achieved in the declared evaluation.
