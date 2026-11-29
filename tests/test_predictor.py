"""Regression tests for duplicate counting and information leakage."""
from copy import deepcopy
import unittest

from predictor import FEATURES, build_features, clean_schedule


def api_game(game_id=1):
    return {
        "gamePk": game_id, "season": "2026", "gameType": "R",
        "gameDate": "2026-04-01T19:00:00Z", "officialDate": "2026-04-01",
        "status": {"abstractGameState": "Final", "detailedState": "Final"},
        "teams": {
            "home": {"team": {"id": 1, "name": "Home"}, "score": 4},
            "away": {"team": {"id": 2, "name": "Away"}, "score": 2},
        },
    }


def payload(*games):
    return {"dates": [{"date": "2026-04-01", "games": list(games)}]}


def feature_games():
    games = []
    for game_id, day in enumerate(("01", "02", "02", "03"), start=1):
        game = api_game(game_id)
        game["officialDate"] = f"2026-04-{day}"
        game["gameDate"] = f"2026-04-{day}T{17 + game_id}:00:00Z"
        games.extend(clean_schedule(payload(game))[0])
    return games


class ScheduleTests(unittest.TestCase):
    def test_duplicate_game_counted_once(self):
        game = api_game()
        rows, audit = clean_schedule(payload(game, deepcopy(game)))
        self.assertEqual(len(rows), 1)
        self.assertEqual(audit["duplicate_rows"], 1)

    def test_cancelled_game_excluded(self):
        game = api_game()
        game["status"]["detailedState"] = "Cancelled"
        self.assertEqual(clean_schedule(payload(game))[0], [])

    def test_resumed_game_excluded_even_if_one_record_lacks_flag(self):
        game = api_game()
        resumed = deepcopy(game)
        resumed["resumeDate"] = "2026-04-02"
        self.assertEqual(clean_schedule(payload(game, resumed))[0], [])

    def test_conflicting_outcomes_fail(self):
        game = api_game()
        other = deepcopy(game)
        other["teams"]["home"]["score"] = 7
        with self.assertRaises(ValueError):
            clean_schedule(payload(game, other))


class FeatureTests(unittest.TestCase):
    def test_current_and_same_day_results_do_not_change_features(self):
        games = feature_games()
        original = build_features(games, minimum_history=1)
        changed = deepcopy(games)
        changed[1]["home_runs"] = 0
        changed[1]["away_runs"] = 30
        updated = build_features(changed, minimum_history=1)
        for game_id in (2, 3):
            before = original.loc[original.game_id == game_id, FEATURES].to_numpy()
            after = updated.loc[updated.game_id == game_id, FEATURES].to_numpy()
            self.assertTrue((before == after).all())
        self.assertFalse((original.iloc[-1][FEATURES] == updated.iloc[-1][FEATURES]).all())

    def test_future_results_do_not_change_earlier_features(self):
        games = feature_games()
        original = build_features(games, minimum_history=1)
        games[-1]["home_runs"] = 100
        updated = build_features(games, minimum_history=1)
        self.assertTrue((original[FEATURES] == updated[FEATURES]).all().all())

    def test_history_resets_for_new_season(self):
        games = feature_games()
        game = deepcopy(games[-1])
        game.update(game_id=100, season=2027, date="2027-04-01", start_time_utc="2027-04-01T19:00:00Z")
        frame = build_features(games + [game], minimum_history=1)
        self.assertNotIn(100, frame.game_id.tolist())


if __name__ == "__main__":
    unittest.main()
