import tempfile
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from streamsense.analytics.product_events import ProductEventStore


class TestProductEventStore(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_events.db"
        self.store = ProductEventStore(self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_database_initializes(self):
        self.assertTrue(self.db_path.exists())
        self.assertEqual(self.store.count_events(), 0)

    def test_valid_event_is_logged(self):
        result = self.store.log_event(
            event_type="session_start",
            session_id="session-1",
            user_id=1,
        )
        self.assertTrue(result)
        self.assertEqual(self.store.count_events(), 1)

    def test_invalid_event_type_rejected(self):
        with self.assertRaises(ValueError):
            self.store.log_event(
                "purchase",
                "session-1",
                1,
            )

    def test_invalid_user_id_rejected(self):
        with self.assertRaises(ValueError):
            self.store.log_event(
                "session_start",
                "session-1",
                0,
            )

    def test_empty_session_rejected(self):
        with self.assertRaises(ValueError):
            self.store.log_event(
                "session_start",
                "",
                1,
            )

    def test_idempotency_key_prevents_duplicate(self):
        args = dict(
            event_type="impression",
            session_id="session-1",
            user_id=1,
            movie_id=318,
            event_key="batch-1:318",
        )

        self.assertTrue(self.store.log_event(**args))
        self.assertFalse(self.store.log_event(**args))
        self.assertEqual(self.store.count_events(), 1)

    def test_impression_batch(self):
        recommendations = [
            {
                "movie_id": 318,
                "rank": 1,
                "recommendation_type": "personalized_svd32",
                "model_score": 0.58,
            },
            {
                "movie_id": 296,
                "rank": 2,
                "recommendation_type": "personalized_svd32",
                "model_score": 0.51,
            },
        ]

        logged = self.store.log_impressions(
            "session-1",
            1,
            recommendations,
            "batch-1",
        )

        self.assertEqual(logged, 2)
        self.assertEqual(self.store.count_events(), 2)

        repeated = self.store.log_impressions(
            "session-1",
            1,
            recommendations,
            "batch-1",
        )

        self.assertEqual(repeated, 0)

    def test_overview_counts(self):
        self.store.log_event("session_start", "session-1", 1)
        self.store.log_event(
            "impression",
            "session-1",
            1,
            movie_id=318,
            recommendation_rank=1,
        )
        overview = self.store.get_overview()

        self.assertEqual(overview["total_events"], 2)
        self.assertEqual(overview["sessions"], 1)
        self.assertEqual(overview["impressions"], 1)

    def test_data_label_is_explicit(self):
        self.store.log_event("session_start", "session-1", 1)
        event = self.store.get_recent_events(1)[0]
        self.assertEqual(event["data_label"], "synthetic_demo")
        self.assertEqual(event["event_origin"], "demo")

    def test_recent_events_limit_validation(self):
        with self.assertRaises(ValueError):
            self.store.get_recent_events(0)


if __name__ == "__main__":
    unittest.main()
