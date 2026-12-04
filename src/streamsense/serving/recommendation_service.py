
from pathlib import Path

import numpy as np
import pandas as pd


class RecommendationService:
    """
    StreamSense 2.0 recommendation serving component.

    Uses:
        - Locked Binary SVD32 model
        - Train + validation interaction history
        - Bayesian popularity fallback

    Important:
        SVD scores are latent-factor ranking scores.
        They are NOT predicted star ratings or probabilities.
    """

    def __init__(self, project_root=None):
        if project_root is None:
            project_root = Path(__file__).resolve().parents[3]

        self.root = Path(project_root)

        self.model_path = (
            self.root
            / "artifacts"
            / "recommendation"
            / "svd32_final_model.npz"
        )

        self.movies_path = (
            self.root
            / "data"
            / "processed"
            / "v2"
            / "movies.csv"
        )

        self.train_path = (
            self.root
            / "data"
            / "processed"
            / "v2"
            / "train.csv"
        )

        self.validation_path = (
            self.root
            / "data"
            / "processed"
            / "v2"
            / "validation.csv"
        )

        self._load_model()
        self._load_catalogue()
        self._load_interaction_history()
        self._build_popularity_fallback()

        print("RecommendationService initialized successfully.")

    # ---------------------------------------------------------
    # 1. MODEL LOADING
    # ---------------------------------------------------------

    def _load_model(self):

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model artifact missing: {self.model_path}"
            )

        with np.load(self.model_path, allow_pickle=False) as data:

            self.user_factors = data["user_factors"].astype(
                np.float32
            )

            self.movie_factors = data["movie_factors"].astype(
                np.float32
            )

            self.user_ids = data["user_ids"].astype(np.int32)
            self.movie_ids = data["movie_ids"].astype(np.int32)

            self.dimensions = int(data["dimensions"][0])
            self.threshold = float(data["threshold"][0])

        if self.user_factors.ndim != 2:
            raise ValueError("Invalid user factor dimensions.")

        if self.movie_factors.ndim != 2:
            raise ValueError("Invalid movie factor dimensions.")

        if self.user_factors.shape[0] != len(self.user_ids):
            raise ValueError("User factor mapping mismatch.")

        if self.movie_factors.shape[0] != len(self.movie_ids):
            raise ValueError("Movie factor mapping mismatch.")

        if self.user_factors.shape[1] != self.dimensions:
            raise ValueError("User latent dimension mismatch.")

        if self.movie_factors.shape[1] != self.dimensions:
            raise ValueError("Movie latent dimension mismatch.")

        if not np.isfinite(self.user_factors).all():
            raise ValueError("Non-finite values in user factors.")

        if not np.isfinite(self.movie_factors).all():
            raise ValueError("Non-finite values in movie factors.")

        if len(np.unique(self.user_ids)) != len(self.user_ids):
            raise ValueError("Duplicate user IDs in model.")

        if len(np.unique(self.movie_ids)) != len(self.movie_ids):
            raise ValueError("Duplicate movie IDs in model.")

        self.user_index = {
            int(user_id): index
            for index, user_id in enumerate(self.user_ids)
        }

        self.movie_index = {
            int(movie_id): index
            for index, movie_id in enumerate(self.movie_ids)
        }

        print(
            f"Model loaded: {len(self.user_ids)} users | "
            f"{len(self.movie_ids)} movies | "
            f"{self.dimensions} latent factors"
        )

    # ---------------------------------------------------------
    # 2. MOVIE CATALOGUE
    # ---------------------------------------------------------

    def _load_catalogue(self):

        if not self.movies_path.exists():
            raise FileNotFoundError(self.movies_path)

        self.movies = pd.read_csv(self.movies_path)

        required_columns = {
            "movie_id",
            "title",
            "genres"
        }

        missing = required_columns - set(self.movies.columns)

        if missing:
            raise ValueError(
                f"Movie catalogue missing columns: {missing}"
            )

        if self.movies["movie_id"].duplicated().any():
            raise ValueError("Duplicate movie IDs in catalogue.")

        self.movies["movie_id"] = self.movies[
            "movie_id"
        ].astype(int)

        model_movie_ids = set(map(int, self.movie_ids))
        catalogue_movie_ids = set(self.movies["movie_id"])

        missing_metadata = model_movie_ids - catalogue_movie_ids

        if missing_metadata:
            raise ValueError(
                f"{len(missing_metadata)} model movies lack metadata."
            )

        print(f"Catalogue loaded: {len(self.movies)} movies")

    # ---------------------------------------------------------
    # 3. INTERACTION HISTORY
    # ---------------------------------------------------------

    def _load_interaction_history(self):

        train = pd.read_csv(self.train_path)
        validation = pd.read_csv(self.validation_path)

        required = {"user_id", "movie_id", "rating"}

        for name, frame in [
            ("train", train),
            ("validation", validation)
        ]:
            missing = required - set(frame.columns)

            if missing:
                raise ValueError(
                    f"{name} data missing columns: {missing}"
                )

        interactions = pd.concat(
            [train, validation],
            ignore_index=True
        )

        interactions["user_id"] = interactions[
            "user_id"
        ].astype(int)

        interactions["movie_id"] = interactions[
            "movie_id"
        ].astype(int)

        interactions["rating"] = interactions[
            "rating"
        ].astype(float)

        self.interactions = interactions

        # Exclude every movie already rated by each user.
        self.seen_by_user = (
            interactions
            .groupby("user_id")["movie_id"]
            .apply(set)
            .to_dict()
        )

        print(
            f"Interaction history loaded: "
            f"{len(interactions):,} interactions"
        )

    # ---------------------------------------------------------
    # 4. POPULARITY FALLBACK
    # ---------------------------------------------------------

    def _build_popularity_fallback(self):

        grouped = (
            self.interactions
            .groupby("movie_id")
            .agg(
                rating_count=("rating", "count"),
                average_rating=("rating", "mean"),
                positive_count=(
                    "rating",
                    lambda values: (values >= self.threshold).sum()
                )
            )
            .reset_index()
        )

        global_mean = float(
            self.interactions["rating"].mean()
        )

        # Minimum rating count used for Bayesian smoothing.
        minimum_votes = 25

        grouped["bayesian_score"] = (
            (
                grouped["rating_count"]
                / (
                    grouped["rating_count"]
                    + minimum_votes
                )
            )
            * grouped["average_rating"]
            +
            (
                minimum_votes
                / (
                    grouped["rating_count"]
                    + minimum_votes
                )
            )
            * global_mean
        )

        self.popularity = grouped

        # Include catalogue movies with no rating history.
        self.catalogue = self.movies.merge(
            grouped,
            on="movie_id",
            how="left"
        )

        self.catalogue["rating_count"] = (
            self.catalogue["rating_count"]
            .fillna(0)
            .astype(int)
        )

        self.catalogue["positive_count"] = (
            self.catalogue["positive_count"]
            .fillna(0)
            .astype(int)
        )

        self.catalogue["average_rating"] = (
            self.catalogue["average_rating"]
            .fillna(0)
        )

        self.catalogue["bayesian_score"] = (
            self.catalogue["bayesian_score"]
            .fillna(0)
        )

        print("Popularity fallback prepared.")

    # ---------------------------------------------------------
    # 5. INPUT VALIDATION
    # ---------------------------------------------------------

    @staticmethod
    def _validate_user_id(user_id):

        if isinstance(user_id, bool):
            raise ValueError("User ID must be an integer.")

        try:
            converted = int(user_id)
        except (ValueError, TypeError, OverflowError):
            raise ValueError("User ID must be an integer.")

        if str(user_id).strip() != str(converted):
            raise ValueError("User ID must be a valid integer.")

        if converted <= 0:
            raise ValueError("User ID must be positive.")

        return converted

    @staticmethod
    def _validate_k(k):

        if isinstance(k, bool):
            raise ValueError("Recommendation count must be an integer.")

        try:
            converted = int(k)
        except (ValueError, TypeError, OverflowError):
            raise ValueError("Recommendation count must be an integer.")

        if converted != k:
            raise ValueError("Recommendation count must be an integer.")

        if converted < 1 or converted > 100:
            raise ValueError(
                "Recommendation count must be between 1 and 100."
            )

        return converted

    # ---------------------------------------------------------
    # 6. PERSONALIZED RECOMMENDATIONS
    # ---------------------------------------------------------

    def _personalized_recommendations(
        self,
        user_id,
        k,
        exclude_seen=True
    ):

        user_position = self.user_index[user_id]

        user_vector = self.user_factors[user_position]

        # Dot product between user and movie latent factors.
        scores = self.movie_factors @ user_vector

        candidates = pd.DataFrame({
            "movie_id": self.movie_ids.astype(int),
            "model_score": scores.astype(float)
        })

        if exclude_seen:

            seen = self.seen_by_user.get(user_id, set())

            candidates = candidates[
                ~candidates["movie_id"].isin(seen)
            ]

        candidates = candidates.merge(
            self.catalogue[
                [
                    "movie_id",
                    "title",
                    "genres",
                    "rating_count",
                    "average_rating",
                    "bayesian_score"
                ]
            ],
            on="movie_id",
            how="left"
        )

        candidates = candidates.dropna(subset=["title"])

        candidates = candidates.sort_values(
            by=[
                "model_score",
                "bayesian_score",
                "movie_id"
            ],
            ascending=[
                False,
                False,
                True
            ]
        )

        result = candidates.head(k).copy()

        result.insert(
            0,
            "rank",
            range(1, len(result) + 1)
        )

        result["recommendation_type"] = "personalized_svd32"

        result["recommendation_basis"] = (
            "Personalized latent-factor ranking; "
            "the score is not an explanation."
        )

        return result

    # ---------------------------------------------------------
    # 7. POPULARITY FALLBACK
    # ---------------------------------------------------------

    def _fallback_recommendations(
        self,
        k,
        exclude_movies=None
    ):

        candidates = self.catalogue.copy()

        if exclude_movies:
            candidates = candidates[
                ~candidates["movie_id"].isin(exclude_movies)
            ]

        candidates = candidates.sort_values(
            by=[
                "bayesian_score",
                "positive_count",
                "rating_count",
                "movie_id"
            ],
            ascending=[
                False,
                False,
                False,
                True
            ]
        )

        result = candidates.head(k).copy()

        result.insert(
            0,
            "rank",
            range(1, len(result) + 1)
        )

        result["model_score"] = np.nan

        result["recommendation_type"] = "popularity_fallback"

        result["recommendation_basis"] = (
            "Catalogue popularity and Bayesian-smoothed rating."
        )

        return result

    # ---------------------------------------------------------
    # 8. PUBLIC RECOMMENDATION INTERFACE
    # ---------------------------------------------------------

    def recommend(
        self,
        user_id,
        k=10,
        exclude_seen=True
    ):

        user_id = self._validate_user_id(user_id)
        k = self._validate_k(k)

        if not isinstance(exclude_seen, bool):
            raise ValueError(
                "exclude_seen must be a Boolean value."
            )

        # Unknown users receive a popularity-based fallback.
        if user_id not in self.user_index:

            result = self._fallback_recommendations(k)

            result["requested_user_id"] = user_id

            return self._format_output(result)

        result = self._personalized_recommendations(
            user_id=user_id,
            k=k,
            exclude_seen=exclude_seen
        )

        # Fallback if the personalized candidate pool is empty.
        if result.empty:

            seen = (
                self.seen_by_user.get(user_id, set())
                if exclude_seen
                else set()
            )

            result = self._fallback_recommendations(
                k=k,
                exclude_movies=seen
            )

        # If fewer than K personalized recommendations are available,
        # fill remaining slots using unseen popular catalogue movies.
        elif len(result) < k:

            seen = (
                self.seen_by_user.get(user_id, set())
                if exclude_seen
                else set()
            )

            already_selected = set(result["movie_id"])

            excluded = seen.union(already_selected)

            fallback = self._fallback_recommendations(
                k=k - len(result),
                exclude_movies=excluded
            )

            fallback["rank"] = range(
                len(result) + 1,
                len(result) + len(fallback) + 1
            )

            result = pd.concat(
                [result, fallback],
                ignore_index=True
            )

        result["requested_user_id"] = user_id

        return self._format_output(result)

    # ---------------------------------------------------------
    # 9. OUTPUT FORMATTING
    # ---------------------------------------------------------

    @staticmethod
    def _format_output(result):

        output_columns = [
            "requested_user_id",
            "rank",
            "movie_id",
            "title",
            "genres",
            "model_score",
            "average_rating",
            "rating_count",
            "recommendation_type",
            "recommendation_basis"
        ]

        for column in output_columns:
            if column not in result.columns:
                result[column] = np.nan

        return (
            result[output_columns]
            .reset_index(drop=True)
        )

    # ---------------------------------------------------------
    # 10. USER HISTORY SUMMARY
    # ---------------------------------------------------------

    def get_user_summary(self, user_id):

        user_id = self._validate_user_id(user_id)

        if user_id not in self.user_index:
            return {
                "user_id": user_id,
                "known_user": False,
                "rated_movies": 0,
                "recommendation_strategy": "popularity_fallback"
            }

        history = self.interactions[
            self.interactions["user_id"] == user_id
        ]

        return {
            "user_id": user_id,
            "known_user": True,
            "rated_movies": int(history["movie_id"].nunique()),
            "average_rating": round(
                float(history["rating"].mean()), 3
            ),
            "positive_ratings": int(
                (history["rating"] >= self.threshold).sum()
            ),
            "recommendation_strategy": "binary_svd_32"
        }


# -------------------------------------------------------------
# SMOKE TEST
# -------------------------------------------------------------

if __name__ == "__main__":

    print("\n" + "=" * 75)
    print("STREAMSENSE 2.0 | RECOMMENDATION SERVING SMOKE TEST")
    print("=" * 75)

    service = RecommendationService()

    # Test 1: Known user
    print("\n[TEST 1] PERSONALIZED RECOMMENDATIONS")

    known_user = int(service.user_ids[0])

    recommendations = service.recommend(
        user_id=known_user,
        k=10
    )

    print(recommendations.to_string(index=False))

    print("\nUser summary:")
    print(service.get_user_summary(known_user))

    assert len(recommendations) == 10
    assert recommendations["movie_id"].nunique() == 10

    seen = service.seen_by_user.get(known_user, set())

    assert not set(recommendations["movie_id"]).intersection(seen)

    assert recommendations["recommendation_type"].eq(
        "personalized_svd32"
    ).all()

    print("Known-user test: PASSED")

    # Test 2: Unknown user
    print("\n[TEST 2] UNKNOWN USER FALLBACK")

    unknown_user = 999999

    fallback = service.recommend(
        user_id=unknown_user,
        k=10
    )

    print(fallback.to_string(index=False))

    assert len(fallback) == 10

    assert fallback["recommendation_type"].eq(
        "popularity_fallback"
    ).all()

    print("Unknown-user test: PASSED")

    # Test 3: Different K
    print("\n[TEST 3] CONFIGURABLE TOP-K")

    top_five = service.recommend(
        user_id=known_user,
        k=5
    )

    assert len(top_five) == 5

    print("Top-5 test: PASSED")

    # Test 4: Input validation
    print("\n[TEST 4] INVALID INPUT HANDLING")

    invalid_inputs = [
        (known_user, 0),
        (known_user, 101),
        (known_user, 1.5),
        (-1, 10)
    ]

    for test_user, test_k in invalid_inputs:

        try:
            service.recommend(test_user, test_k)
        except ValueError:
            continue
        else:
            raise AssertionError(
                f"Invalid input accepted: {test_user}, {test_k}"
            )

    print("Input validation test: PASSED")

    print("\n" + "=" * 75)
    print("ALL SERVING SMOKE TESTS PASSED")
    print("=" * 75)
