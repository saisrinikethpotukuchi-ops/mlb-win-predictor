# Expanded automated test coverage

This update adds 28 tests to the original 7, for 35 test methods. All 35 passed during verification. All network responses in the added download tests are simulated. The integration tests fit the real model on small synthetic seasons and write outputs into temporary folders.

## Install this update

Extract `mlb-test-coverage-update.zip` into your existing `mlb-win-predictor` project folder. Place `test_additional.py` inside the existing `tests` folder. Put `requirements-dev.txt`, `TESTING.md`, and `.gitignore` in the project root. The supplied `.gitignore` extends the original project's exclusions with coverage output files; merge those entries if you have customized your own `.gitignore`.

Run from the existing project folder in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m coverage run --branch --source=predictor -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m coverage report -m
.\.venv\Scripts\python.exe -m coverage html
Invoke-Item .\htmlcov\index.html
```

The existing `tests/test_predictor.py` must remain present because the new tests reuse its synthetic game builders. Ordinary unittest execution still works without installing coverage.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Measured coverage

Coverage.py measured the `predictor.py` module, including its command-line entry point. Tests and third-party packages are outside this measurement.

| Metric | Original suite | Expanded suite |
| --- | --- | --- |
| Test methods | 7 | 35 |
| Executed statements | 80 / 157 | 151 / 157 |
| Covered branches | 27 / 48 | 46 / 48 |
| Combined statement and branch coverage | 52% | 96% |

Six command-line argument parsing statements remain untested by this suite. Two branch destinations remain uncovered. Coverage indicates what code executed; passing assertions provide evidence for the specific behaviours checked. The download tests simulate API responses, so they cannot detect changes to the live MLB service. Predictive accuracy is a separate measurement.

## New checks

- Schedule cleaning excludes ties, postseason games, unfinished games, and missing scores, and handles postponed/final duplicates.
- Feature checks verify rolling-window arithmetic, ten-game warm-up, sufficient history for both teams, home/away sign conventions, and input ordering.
- Metric checks compare accuracy, log loss, Brier score, and AUC with hand-calculated examples and exercise the 0.50 threshold and single-class labels.
- Download checks exercise cache reuse, forced refresh, retry success, repeated network failure, and malformed response rejection.
- Full backtest checks verify exported probabilities and counts, saved metrics, and training/scaling isolation from test-season outcomes.
- Failure checks exercise invalid year ranges, no completed games, insufficient history, single-class training labels, and an ineligible test season.

## Publish the update

After the suite passes on your machine, run these commands in your existing Git repository.

```powershell
git add tests/test_additional.py requirements-dev.txt TESTING.md .gitignore
git commit -m "Expand predictor coverage with 28 additional automated tests"
git push
```

The historical README/results documents describe the original seven-test run. This document records the expanded suite. When revising your portfolio description, a suitable phrase is "Validated data processing and backtesting with 35 automated tests, achieving 96% combined statement and branch coverage of the predictor module."

Coverage.py documentation is available at https://coverage.readthedocs.io/en/latest/.
