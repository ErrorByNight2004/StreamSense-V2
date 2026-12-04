import sys
import sqlite3
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from streamsense.experiments.experiment_store import (
    ExperimentStore,
    CONTROL,
    TREATMENT,
)


class TestExperimentStore(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.store = ExperimentStore(project_root=self.root)

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_product_database(self):
        self.store.product_db_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        connection = sqlite3.connect(
            str(self.store.product_db_path)
        )

        connection.execute("""
            CREATE TABLE product_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                session_id TEXT NOT NULL,
                user_id INTEGER NOT NULL,
                movie_id INTEGER NOT NULL
            )
        """)

        connection.commit()
        connection.close()

    def test_assignment_is_deterministic(self):
        first = self.store.assign_variant(123)
        second = self.store.assign_variant(123)

        self.assertEqual(first, second)
        self.assertIn(first, [CONTROL, TREATMENT])

    def test_assignment_distribution_is_approximately_50_50(self):
        assignments = [
            self.store.assign_variant(user_id)
            for user_id in range(1, 1001)
        ]

        control_count = assignments.count(CONTROL)
        treatment_count = assignments.count(TREATMENT)

        self.assertEqual(
            control_count + treatment_count, 1000
        )

        self.assertGreater(control_count, 450)
        self.assertLess(control_count, 550)

        self.assertGreater(treatment_count, 450)
        self.assertLess(treatment_count, 550)

    def test_assignment_is_persisted(self):
        first = self.store.get_assignment(123)

        with self.store.connect() as connection:
            connection.execute("""
                UPDATE experiment_assignments
                SET variant = ?
                WHERE user_id = 123
            """, (TREATMENT if first == CONTROL else CONTROL,))

        persisted = self.store.get_assignment(123)

        self.assertNotEqual(first, persisted)

    def test_exposure_records_are_inserted(self):
        inserted = self.store.record_exposures(
            user_id=1,
            session_id="session-001",
            variant=CONTROL,
            strategy="svd32",
            recommendations=[
                {"movie_id": 101, "rank": 1},
                {"movie_id": 102, "rank": 2},
                {"movie_id": 103, "rank": 3},
            ],
        )

        self.assertEqual(inserted, 3)

        with self.store.connect() as connection:
            count = connection.execute(
                "SELECT COUNT(*) FROM experiment_exposures"
            ).fetchone()[0]

        self.assertEqual(count, 3)

    def test_duplicate_exposures_are_ignored(self):
        recommendations = [
            {"movie_id": 101, "rank": 1},
            {"movie_id": 102, "rank": 2},
        ]

        first = self.store.record_exposures(
            1, "session-001", CONTROL, "svd32",
            recommendations
        )

        second = self.store.record_exposures(
            1, "session-001", CONTROL, "svd32",
            recommendations
        )

        self.assertEqual(first, 2)
        self.assertEqual(second, 0)

    def test_same_movie_can_be_exposed_in_new_session(self):
        first = self.store.record_exposures(
            1, "session-001", CONTROL, "svd32",
            [{"movie_id": 101, "rank": 1}]
        )

        second = self.store.record_exposures(
            1, "session-002", CONTROL, "svd32",
            [{"movie_id": 101, "rank": 1}]
        )

        self.assertEqual(first, 1)
        self.assertEqual(second, 1)

    def test_invalid_variant_is_rejected(self):
        with self.assertRaises(ValueError):
            self.store.record_exposures(
                1, "session-001", "invalid", "svd32",
                [{"movie_id": 101, "rank": 1}]
            )

    def test_missing_session_id_is_rejected(self):
        with self.assertRaises(ValueError):
            self.store.record_exposures(
                1, "", CONTROL, "svd32",
                [{"movie_id": 101, "rank": 1}]
            )

    def test_missing_movie_ids_are_skipped(self):
        inserted = self.store.record_exposures(
            1, "session-001", CONTROL, "svd32",
            [
                {"movie_id": 101, "rank": 1},
                {"rank": 2},
                {"movie_id": None, "rank": 3},
            ],
        )

        self.assertEqual(inserted, 1)

    def test_empty_recommendations_return_zero(self):
        inserted = self.store.record_exposures(
            1, "session-001", CONTROL, "svd32", []
        )

        self.assertEqual(inserted, 0)

    def test_report_matches_product_events(self):
        self.create_product_database()

        self.store.record_exposures(
            10,
            "control-session",
            CONTROL,
            "svd32",
            [
                {"movie_id": 101, "rank": 1},
                {"movie_id": 102, "rank": 2},
            ],
        )

        self.store.record_exposures(
            20,
            "treatment-session",
            TREATMENT,
            "popularity",
            [
                {"movie_id": 201, "rank": 1},
            ],
        )

        connection = sqlite3.connect(
            str(self.store.product_db_path)
        )

        connection.executemany("""
            INSERT INTO product_events
            (event_type, session_id, user_id, movie_id)
            VALUES (?, ?, ?, ?)
        """, [
            ("detail_view", "control-session", 10, 101),
            ("watchlist_add", "control-session", 10, 102),
            ("detail_view", "treatment-session", 20, 201),
            ("watchlist_add", "treatment-session", 20, 201),
        ])

        connection.commit()
        connection.close()

        report = self.store.get_report()

        self.assertTrue(report["product_events_available"])
        self.assertEqual(report["total_exposures"], 3)

        variants = {
            row["variant"]: row
            for row in report["variants"]
        }

        control = variants[CONTROL]
        treatment = variants[TREATMENT]

        self.assertEqual(control["exposures"], 2)
        self.assertEqual(control["detail_views"], 1)
        self.assertEqual(control["watchlist_adds"], 1)
        self.assertEqual(control["detail_rate"], 0.5)
        self.assertEqual(control["watchlist_rate"], 0.5)

        self.assertEqual(treatment["exposures"], 1)
        self.assertEqual(treatment["detail_views"], 1)
        self.assertEqual(treatment["watchlist_adds"], 1)
        self.assertEqual(treatment["detail_rate"], 1.0)
        self.assertEqual(treatment["watchlist_rate"], 1.0)

    def test_report_without_product_database(self):
        report = self.store.get_report()

        self.assertFalse(report["product_events_available"])
        self.assertEqual(report["total_exposures"], 0)
        self.assertEqual(report["variants"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
