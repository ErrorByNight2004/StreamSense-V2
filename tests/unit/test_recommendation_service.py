
import sys
import unittest
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------
# PROJECT PATH
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


from streamsense.serving.recommendation_service import (
    RecommendationService,
)


# ---------------------------------------------------------
# TEST CONFIGURATION
# ---------------------------------------------------------

class TestRecommendationService(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """
        Load the recommendation service once for the test suite.
        """

        cls.service = RecommendationService(
            project_root=ROOT
        )

        cls.known_user = int(
            cls.service.user_ids[0]
        )

        cls.unknown_user = 999999999

    def get_recommendations(self, user_id, k=10, exclude_seen=True):
        """
        Standardised recommendation helper.
        """

        result = self.service.recommend(
            user_id=user_id,
            k=k,
            exclude_seen=exclude_seen
        )

        self.assertIsInstance(
            result,
            pd.DataFrame,
            "Recommendations should be returned as a DataFrame."
        )

        return result

    # -----------------------------------------------------
    # 1. Known user recommendations
    # -----------------------------------------------------

    def test_known_user_recommendations(self):

        result = self.get_recommendations(
            self.known_user,
            10
        )

        self.assertGreater(
            len(result),
            0
        )

        self.assertLessEqual(
            len(result),
            10
        )

    # -----------------------------------------------------
    # 2. Recommendation schema
    # -----------------------------------------------------

    def test_recommendation_schema(self):

        result = self.get_recommendations(
            self.known_user,
            10
        )

        required_columns = {
            "movie_id",
            "title",
        }

        self.assertTrue(
            required_columns.issubset(
                set(result.columns)
            ),
            f"Missing columns: {required_columns - set(result.columns)}"
        )

    # -----------------------------------------------------
    # 3. No duplicate movie recommendations
    # -----------------------------------------------------

    def test_no_duplicate_movies(self):

        result = self.get_recommendations(
            self.known_user,
            10
        )

        self.assertEqual(
            result["movie_id"].nunique(),
            len(result)
        )

    # -----------------------------------------------------
    # 4. Valid movie IDs
    # -----------------------------------------------------

    def test_recommended_movies_exist_in_catalogue(self):

        result = self.get_recommendations(
            self.known_user,
            10
        )

        valid_movie_ids = set(
            int(movie_id)
            for movie_id in self.service.movie_ids
        )

        recommended_ids = set(
            int(movie_id)
            for movie_id in result["movie_id"]
        )

        self.assertTrue(
            recommended_ids.issubset(valid_movie_ids)
        )

    # -----------------------------------------------------
    # 5. Seen movie exclusion
    # -----------------------------------------------------

    def test_seen_movies_are_excluded(self):

        result = self.get_recommendations(
            self.known_user,
            10,
            exclude_seen=True
        )

        history = self.service.seen_by_user

        seen_movies = history.get(
            self.known_user,
            set()
        )

        recommended_movies = set(
            int(movie_id)
            for movie_id in result["movie_id"]
        )

        self.assertTrue(
            recommended_movies.isdisjoint(
                set(int(x) for x in seen_movies)
            )
        )

    # -----------------------------------------------------
    # 6. Top 5 recommendations
    # -----------------------------------------------------

    def test_top_5_recommendations(self):

        result = self.get_recommendations(
            self.known_user,
            5
        )

        self.assertLessEqual(
            len(result),
            5
        )

    # -----------------------------------------------------
    # 7. Top 20 recommendations
    # -----------------------------------------------------

    def test_top_20_recommendations(self):

        result = self.get_recommendations(
            self.known_user,
            20
        )

        self.assertLessEqual(
            len(result),
            20
        )

    # -----------------------------------------------------
    # 8. Unknown user fallback
    # -----------------------------------------------------

    def test_unknown_user_fallback(self):

        result = self.get_recommendations(
            self.unknown_user,
            10
        )

        self.assertGreater(
            len(result),
            0
        )

        self.assertLessEqual(
            len(result),
            10
        )

    # -----------------------------------------------------
    # 9. Recommendation scores are finite
    # -----------------------------------------------------

    def test_recommendation_scores_are_finite(self):

        result = self.get_recommendations(
            self.known_user,
            10
        )

        score_columns = [
            column
            for column in result.columns
            if "score" in column.lower()
        ]

        for column in score_columns:

            self.assertTrue(
                pd.to_numeric(
                    result[column],
                    errors="coerce"
                ).notna().all()
            )

            self.assertTrue(
                pd.Series(
                    pd.to_numeric(result[column])
                ).map(
                    lambda value: abs(value) != float("inf")
                ).all()
            )

    # -----------------------------------------------------
    # 10. User summary
    # -----------------------------------------------------

    def test_known_user_summary(self):

        summary = self.service.get_user_summary(
            self.known_user
        )

        self.assertIsNotNone(summary)

        self.assertIsInstance(
            summary,
            dict
        )

    # -----------------------------------------------------
    # 11. Unknown user summary
    # -----------------------------------------------------

    def test_unknown_user_summary(self):

        summary = self.service.get_user_summary(
            self.unknown_user
        )

        self.assertIsNotNone(summary)

        self.assertIsInstance(
            summary,
            dict
        )

    # -----------------------------------------------------
    # 12. Invalid user IDs
    # -----------------------------------------------------

    def test_invalid_user_ids(self):

        invalid_users = [
            -1,
            0,
            "invalid",
            None,
            True,
        ]

        for user_id in invalid_users:

            with self.subTest(user_id=user_id):

                with self.assertRaises(
                    (ValueError, TypeError)
                ):

                    self.service.recommend(
                        user_id,
                        10
                    )

    # -----------------------------------------------------
    # 13. Invalid recommendation limits
    # -----------------------------------------------------

    def test_invalid_k_values(self):

        invalid_values = [
            0,
            -1,
            101,
            1.5,
            "invalid",
            True,
        ]

        for k in invalid_values:

            with self.subTest(k=k):

                with self.assertRaises(
                    (ValueError, TypeError)
                ):

                    self.service.recommend(
                        self.known_user,
                        k
                    )

    # -----------------------------------------------------
    # 14. Invalid exclude_seen parameter
    # -----------------------------------------------------

    def test_invalid_exclude_seen(self):

        with self.assertRaises(
            (ValueError, TypeError)
        ):

            self.service.recommend(
                self.known_user,
                10,
                exclude_seen="yes"
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
