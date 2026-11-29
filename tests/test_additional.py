"""Additional offline tests for data, metrics, downloads, and the full backtest."""
from contextlib import redirect_stdout
from copy import deepcopy
from datetime import date, timedelta
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import URLError

import joblib
import numpy as np
import pandas as pd

import predictor
from test_predictor import api_game, payload, feature_games


def season_payload(year, count=16):
    """Small dated season with both outcomes after the ten-game warm-up."""
    days = []
    for index in range(count):
        game = api_game(year * 100 + index)
        day = (date(year, 4, 1) + timedelta(days=index)).isoformat()
        game.update(season=str(year), officialDate=day, gameDate=day + "T19:00:00Z")
        game["teams"]["home"]["score"] = 4 if index % 2 else 1
        days.append({"date": day, "games": [game]})
    return {"dates": days}


class AdditionalScheduleTests(unittest.TestCase):
    def test_tied_game_excluded(self):
        game = api_game()
        game["teams"]["home"]["score"] = 2
        rows, audit = predictor.clean_schedule(payload(game))
        self.assertEqual(rows, [])
        self.assertEqual(audit["excluded_ties"], 1)

    def test_postseason_excluded(self):
        game = api_game()
        game["gameType"] = "W"
        self.assertEqual(predictor.clean_schedule(payload(game))[0], [])

    def test_missing_score_excluded(self):
        for side in ("home", "away"):
            with self.subTest(side=side):
                game = api_game()
                del game["teams"][side]["score"]
                self.assertEqual(predictor.clean_schedule(payload(game))[0], [])

    def test_live_game_excluded_even_with_scores(self):
        game = api_game()
        game["status"]["detailedState"] = "In Progress"
        self.assertEqual(predictor.clean_schedule(payload(game))[0], [])

    def test_postponed_and_final_versions_keep_one_completed_game(self):
        postponed, final = api_game(), api_game()
        postponed["status"]["detailedState"] = "Postponed"
        final.update(officialDate="2026-04-03", gameDate="2026-04-03T19:00:00Z")
        rows, _ = predictor.clean_schedule(payload(postponed, final))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["date"], "2026-04-03")

    def test_empty_schedule_has_zero_counts(self):
        rows, audit = predictor.clean_schedule({"dates": []})
        self.assertEqual(rows, [])
        self.assertEqual(audit["retained_games"], 0)

    def test_missing_official_date_falls_back_to_start_date(self):
        game = api_game()
        del game["officialDate"]
        self.assertEqual(predictor.clean_schedule(payload(game))[0][0]["date"], "2026-04-01")


class AdditionalFeatureTests(unittest.TestCase):
    def test_rolling_windows_use_correct_prior_games(self):
        history = [(0, -2)] * 10 + [(1, 1)] * 20 + [(0, 3)] * 10
        expected = [0, 3, 20 / 30, 50 / 30, 0.5, 0.75]
        np.testing.assert_allclose(predictor.team_features(history), expected)

    def test_short_thirty_game_window_uses_available_history(self):
        history = [(1, 3), (0, -1)]
        np.testing.assert_allclose(predictor.team_features(history), [0.5, 1] * 3)

    def test_default_warmup_requires_ten_prior_games(self):
        games, _ = predictor.clean_schedule(season_payload(2026, 11))
        frame = predictor.build_features(games)
        self.assertEqual(frame.game_id.tolist(), [202610])

    def test_both_teams_need_history(self):
        games = feature_games()
        games[1]["away_id"] = 999
        frame = predictor.build_features(games, minimum_history=1)
        self.assertNotIn(2, frame.game_id.tolist())

    def test_home_minus_away_feature_direction(self):
        frame = predictor.build_features(feature_games(), minimum_history=1)
        np.testing.assert_allclose(frame.iloc[0][predictor.FEATURES].to_numpy(dtype=float), [1, 4] * 3)

    def test_input_order_does_not_change_features(self):
        games = feature_games()
        original = predictor.build_features(games, minimum_history=1)
        reversed_input = predictor.build_features(list(reversed(games)), minimum_history=1)
        pd.testing.assert_frame_equal(original, reversed_input)


class MetricTests(unittest.TestCase):
    def test_hand_calculated_metrics(self):
        metrics = predictor.evaluate(np.array([1, 0]), np.array([0.8, 0.2]))
        self.assertEqual(metrics["correct"], 2)
        self.assertEqual(metrics["accuracy"], 1)
        self.assertAlmostEqual(metrics["log_loss"], -np.log(0.8))
        self.assertAlmostEqual(metrics["brier_score"], 0.04)
        self.assertEqual(metrics["roc_auc"], 1)

    def test_probability_half_selects_home(self):
        metrics = predictor.evaluate(np.array([1, 0]), np.array([0.5, 0.5]))
        self.assertEqual(metrics["correct"], 1)
        self.assertEqual(metrics["accuracy"], 0.5)

    def test_one_class_returns_no_auc(self):
        metrics = predictor.evaluate(np.array([1, 1]), np.array([0.8, 0.9]))
        self.assertIsNone(metrics["roc_auc"])
        self.assertTrue(np.isfinite(metrics["log_loss"]))


class DownloadTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        root_patch = patch.object(predictor, "ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)

    def response(self, value):
        return io.BytesIO(json.dumps(value).encode())

    def test_successful_download_cached_without_second_network_call(self):
        schedule = season_payload(2026)
        with patch.object(predictor, "urlopen", return_value=self.response(schedule)) as request:
            first = predictor.download_season(2026)
            second = predictor.download_season(2026)
        self.assertEqual(first, second)
        self.assertEqual(first[0], schedule)
        self.assertEqual(len(first[1]["download_sha256"]), 64)
        request.assert_called_once()

    def test_refresh_replaces_cached_response(self):
        with patch.object(predictor, "urlopen", return_value=self.response(season_payload(2026, 12))):
            predictor.download_season(2026)
        updated = season_payload(2026, 16)
        with patch.object(predictor, "urlopen", return_value=self.response(updated)) as request:
            result, _ = predictor.download_season(2026, refresh=True)
        self.assertEqual(result, updated)
        request.assert_called_once()

    def test_transient_network_failure_retries(self):
        with patch.object(predictor, "urlopen", side_effect=[URLError("offline"), self.response({"dates": []})]) as request:
            with patch.object(predictor.time, "sleep"):
                result, _ = predictor.download_season(2026)
        self.assertEqual(result, {"dates": []})
        self.assertEqual(request.call_count, 2)

    def test_network_failure_stops_after_three_attempts(self):
        with patch.object(predictor, "urlopen", side_effect=URLError("offline")) as request:
            with patch.object(predictor.time, "sleep"):
                with self.assertRaises(URLError):
                    predictor.download_season(2026)
        self.assertEqual(request.call_count, 3)
        self.assertFalse((self.root / "data/raw/schedule_2026.json").exists())

    def test_unexpected_response_is_rejected(self):
        with patch.object(predictor, "urlopen", return_value=self.response({"error": "bad response"})):
            with self.assertRaisesRegex(ValueError, "Unexpected schedule"):
                predictor.download_season(2026)


class BacktestIntegrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        root_patch = patch.object(predictor, "ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        output_patch = redirect_stdout(io.StringIO())
        output_patch.__enter__()
        self.addCleanup(output_patch.__exit__, None, None, None)

    def run_fixture(self, schedules):
        def download(year, refresh=False):
            return schedules[year], {"season": year, "source": "synthetic test fixture"}
        with patch.object(predictor, "download_season", side_effect=download):
            return predictor.backtest(2025, 2026)

    def test_end_to_end_exports_unique_probabilities_and_correct_counts(self):
        summary = self.run_fixture({year: season_payload(year) for year in (2025, 2026)})
        output = pd.read_csv(self.root / "results/predictions_2026.csv")
        self.assertEqual(summary["training_games"], 6)
        self.assertEqual(len(output), 6)
        self.assertTrue(output.game_id.is_unique)
        self.assertTrue(output.home_win_probability.between(0, 1).all())
        self.assertEqual(int(output.correct.sum()), summary["model_metrics"]["correct"])
        expected = np.where(output.home_win_probability >= 0.5, output.home_team, output.away_team)
        self.assertEqual(output.predicted_winner.tolist(), expected.tolist())
        saved = json.loads((self.root / "results/metrics.json").read_text())
        self.assertEqual(saved["model_metrics"], summary["model_metrics"])

    def test_test_season_outcomes_do_not_affect_fitted_model_or_scaler(self):
        schedules = {year: season_payload(year) for year in (2025, 2026)}
        first = self.run_fixture(schedules)
        first_model = joblib.load(self.root / "models/baseline.joblib")["model"]
        changed = deepcopy(schedules)
        for day in changed[2026]["dates"]:
            day["games"][0]["teams"]["home"]["score"] = 100
        second = self.run_fixture(changed)
        second_model = joblib.load(self.root / "models/baseline.joblib")["model"]
        np.testing.assert_allclose(first_model[0].mean_, second_model[0].mean_)
        np.testing.assert_allclose(first_model[-1].coef_, second_model[-1].coef_)
        np.testing.assert_allclose(first_model[-1].intercept_, second_model[-1].intercept_)
        self.assertEqual(first["training_home_win_probability"], second["training_home_win_probability"])
        self.assertEqual(first_model[0].feature_names_in_.tolist(), predictor.FEATURES)

    def test_invalid_year_range_rejected_before_download(self):
        with patch.object(predictor, "download_season") as download:
            with self.assertRaisesRegex(ValueError, "Start year"):
                predictor.backtest(2026, 2026)
        download.assert_not_called()

    def test_season_without_completed_games_rejected(self):
        with self.assertRaisesRegex(ValueError, "No completed games"):
            self.run_fixture({2025: {"dates": []}})

    def test_insufficient_history_rejected(self):
        with self.assertRaisesRegex(ValueError, "Insufficient history"):
            self.run_fixture({year: season_payload(year, 5) for year in (2025, 2026)})

    def test_one_class_training_data_rejected(self):
        schedules = {year: season_payload(year) for year in (2025, 2026)}
        for day in schedules[2025]["dates"]:
            day["games"][0]["teams"]["home"]["score"] = 4
        with self.assertRaisesRegex(ValueError, "both classes"):
            self.run_fixture(schedules)

    def test_test_season_without_eligible_games_rejected(self):
        with self.assertRaisesRegex(ValueError, "eligible test games"):
            self.run_fixture({2025: season_payload(2025), 2026: season_payload(2026, 5)})


if __name__ == "__main__":
    unittest.main()
