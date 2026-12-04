import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fastapi.testclient import TestClient
from streamsense.api.main import app


class TestStreamSenseAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client_context = TestClient(app)
        cls.client = cls.client_context.__enter__()
        cls.service = app.state.recommendation_service

    @classmethod
    def tearDownClass(cls):
        cls.client_context.__exit__(None, None, None)

    def test_root_endpoint(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertEqual(data["application"], "StreamSense 2.0")
        self.assertEqual(data["version"], "2.1.0")
        self.assertEqual(data["documentation"], "/docs")

    def test_health_endpoint(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["model_loaded"])
        self.assertEqual(data["users"], 6040)
        self.assertEqual(data["movies"], 3883)

    def test_known_user_recommendations(self):
        response = self.client.get("/recommendations/1?k=5")

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["user_id"], 1)
        self.assertEqual(data["count"], 5)
        self.assertEqual(len(data["recommendations"]), 5)
        self.assertTrue(data["recommendation_strategy"])

        movie_ids = [
            item["movie_id"]
            for item in data["recommendations"]
        ]

        self.assertEqual(len(movie_ids), len(set(movie_ids)))

        required_fields = {
            "requested_user_id",
            "rank",
            "movie_id",
            "title",
            "genres",
            "model_score",
            "average_rating",
            "rating_count",
            "recommendation_type",
            "recommendation_basis",
        }

        for item in data["recommendations"]:
            self.assertTrue(required_fields.issubset(item.keys()))
            self.assertIsInstance(item["title"], str)

    def test_seen_movies_are_excluded_by_default(self):
        response = self.client.get("/recommendations/1?k=10")

        self.assertEqual(response.status_code, 200)

        recommended_ids = {
            item["movie_id"]
            for item in response.json()["recommendations"]
        }

        previously_seen = self.service.seen_by_user.get(1, set())

        self.assertTrue(recommended_ids.isdisjoint(previously_seen))

    def test_unknown_user_uses_popularity_fallback(self):
        response = self.client.get("/recommendations/999999?k=5")

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["user_id"], 999999)
        self.assertEqual(data["count"], 5)
        self.assertEqual(
            data["recommendation_strategy"],
            "popularity_fallback",
        )

        for item in data["recommendations"]:
            self.assertIsNone(item["model_score"])

    def test_known_user_summary(self):
        response = self.client.get("/users/1/summary")

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertTrue(data["known_user"])
        self.assertEqual(data["user_id"], 1)
        self.assertGreater(data["rated_movies"], 0)
        self.assertGreater(data["positive_ratings"], 0)

    def test_unknown_user_summary(self):
        response = self.client.get("/users/999999/summary")

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertFalse(data["known_user"])
        self.assertEqual(data["user_id"], 999999)
        self.assertEqual(data["rated_movies"], 0)
        self.assertEqual(
            data["recommendation_strategy"],
            "popularity_fallback",
        )

    def test_existing_catalogue_movie(self):
        response = self.client.get("/catalogue/1")

        self.assertEqual(response.status_code, 200)

        movie = response.json()["movie"]

        self.assertEqual(movie["movie_id"], 1)
        self.assertEqual(movie["title"], "Toy Story (1995)")
        self.assertIn("genres", movie)

    def test_nonexistent_catalogue_movie_returns_404(self):
        response = self.client.get("/catalogue/999999")

        self.assertEqual(response.status_code, 404)

    def test_recommendation_limit_above_maximum_returns_422(self):
        response = self.client.get("/recommendations/1?k=101")

        self.assertEqual(response.status_code, 422)

    def test_recommendation_limit_below_minimum_returns_422(self):
        response = self.client.get("/recommendations/1?k=0")

        self.assertEqual(response.status_code, 422)

    def test_zero_user_id_returns_422(self):
        response = self.client.get("/recommendations/0")

        self.assertEqual(response.status_code, 422)

    def test_zero_movie_id_returns_422(self):
        response = self.client.get("/catalogue/0")

        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main(verbosity=2)
