
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

warnings.filterwarnings("ignore")

# ============================================================
# STREAMSENSE 2.0
# FINAL LOCKED TEST-SET EVALUATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed" / "v2"
ARTIFACTS = ROOT / "artifacts" / "recommendation"
REPORTS = ROOT / "reports" / "recommendations"

ARTIFACTS.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

K = 10
THRESHOLD = 4.0

SVD_DIMENSIONS = 32
BOOTSTRAP_ITERATIONS = 2000
RANDOM_STATE = 42

METRICS = [
    "precision_at_10",
    "recall_at_10",
    "ndcg_at_10",
    "map_at_10",
    "hit_rate_at_10"
]


# ============================================================
# UTILITIES
# ============================================================

def section(message):
    print("\n" + "=" * 76)
    print(message)
    print("=" * 76)


def user_metrics(recommendations, relevant, user_ids):

    output = {}

    for user_id in user_ids:

        user_id = int(user_id)

        actual = relevant.get(user_id, set())
        predicted = recommendations.get(user_id, [])[:K]

        flags = [
            int(movie in actual)
            for movie in predicted
        ]

        hits = sum(flags)

        precision = hits / K
        recall = hits / len(actual) if actual else 0.0

        dcg = sum(
            flag / np.log2(position + 2)
            for position, flag in enumerate(flags)
        )

        ideal = min(len(actual), K)

        idcg = sum(
            1.0 / np.log2(position + 2)
            for position in range(ideal)
        )

        ndcg = dcg / idcg if idcg else 0.0

        cumulative = 0
        ap = 0.0

        for position, flag in enumerate(flags, start=1):

            if flag:
                cumulative += 1
                ap += cumulative / position

        average_precision = (
            ap / min(len(actual), K)
            if actual else 0.0
        )

        output[user_id] = {
            "precision_at_10": precision,
            "recall_at_10": recall,
            "ndcg_at_10": ndcg,
            "map_at_10": average_precision,
            "hit_rate_at_10": float(hits > 0)
        }

    return pd.DataFrame.from_dict(
        output,
        orient="index"
    ).sort_index()


def recommendation_coverage(recommendations, catalogue_size):

    unique = {
        movie
        for recs in recommendations.values()
        for movie in recs
    }

    return {
        "unique_recommended_movies": len(unique),
        "catalogue_coverage": (
            len(unique) / catalogue_size
            if catalogue_size else 0.0
        )
    }


def validate_recommendations(
    recommendations,
    evaluated_users,
    seen,
    movie_ids
):

    catalogue = set(int(m) for m in movie_ids)

    if set(recommendations) != set(map(int, evaluated_users)):
        raise AssertionError(
            "Recommendation users do not match evaluation users."
        )

    for user_id, recs in recommendations.items():

        if len(recs) != K:
            raise AssertionError(
                "Incorrect recommendation count for user {}."
                .format(user_id)
            )

        if len(recs) != len(set(recs)):
            raise AssertionError(
                "Duplicate recommendations for user {}."
                .format(user_id)
            )

        if not set(recs).issubset(catalogue):
            raise AssertionError(
                "Unknown movie recommended for user {}."
                .format(user_id)
            )

        if set(recs) & seen.get(user_id, set()):
            raise AssertionError(
                "Previously rated movie recommended for user {}."
                .format(user_id)
            )


# ============================================================
# RECOMMENDATION GENERATION
# ============================================================

def generate_svd_recommendations(
    scores,
    evaluated_users,
    movie_ids,
    user_map,
    seen,
    popularity
):

    recommendations = {}

    for position, user_id in enumerate(evaluated_users):

        user_id = int(user_id)
        user_index = user_map[user_id]

        rated = seen.get(user_id, set())

        mask = np.array(
            [
                int(movie) not in rated
                for movie in movie_ids
            ],
            dtype=bool
        )

        candidates = movie_ids[mask]

        candidate_scores = scores[user_index, mask]

        tie_break = popularity[mask]

        order = np.lexsort((
            candidates,
            -tie_break,
            -candidate_scores
        ))

        recommendations[user_id] = [
            int(movie)
            for movie in candidates[order[:K]]
        ]

        if (position + 1) % 1000 == 0:

            print(
                "SVD recommendations: {}/{}".format(
                    position + 1,
                    len(evaluated_users)
                )
            )

    return recommendations


def generate_cf_recommendations(
    similarity,
    evaluated_users,
    movie_ids,
    movie_map,
    positive_history,
    seen,
    popularity
):

    recommendations = {}

    for position, user_id in enumerate(evaluated_users):

        user_id = int(user_id)

        history = positive_history.get(user_id, [])

        history_indices = [
            movie_map[movie]
            for movie in history
            if movie in movie_map
        ]

        if history_indices:

            scores = similarity[history_indices].sum(axis=0)

        else:

            scores = np.zeros(
                len(movie_ids),
                dtype=np.float32
            )

        rated = seen.get(user_id, set())

        mask = np.array(
            [
                int(movie) not in rated
                for movie in movie_ids
            ],
            dtype=bool
        )

        candidates = movie_ids[mask]

        order = np.lexsort((
            candidates,
            -popularity[mask],
            -scores[mask]
        ))

        recommendations[user_id] = [
            int(movie)
            for movie in candidates[order[:K]]
        ]

        if (position + 1) % 1000 == 0:

            print(
                "CF recommendations: {}/{}".format(
                    position + 1,
                    len(evaluated_users)
                )
            )

    return recommendations


# ============================================================
# BOOTSTRAP
# ============================================================

def bootstrap_delta(
    model_values,
    control_values,
    seed=RANDOM_STATE
):

    model_values = model_values.sort_index()
    control_values = control_values.sort_index()

    if not model_values.index.equals(control_values.index):

        raise AssertionError(
            "Bootstrap populations do not match."
        )

    differences = (
        model_values.to_numpy(dtype=float)
        - control_values.to_numpy(dtype=float)
    )

    n = len(differences)

    if n == 0:
        raise ValueError("No evaluation users.")

    observed = float(np.mean(differences))

    rng = np.random.default_rng(seed)

    samples = np.empty(
        BOOTSTRAP_ITERATIONS,
        dtype=np.float64
    )

    for i in range(BOOTSTRAP_ITERATIONS):

        indices = rng.integers(
            0,
            n,
            size=n
        )

        samples[i] = np.mean(
            differences[indices]
        )

    lower, upper = np.percentile(
        samples,
        [2.5, 97.5]
    )

    return {
        "observed_mean_difference": observed,
        "ci_95_lower": float(lower),
        "ci_95_upper": float(upper),
        "bootstrap_probability_positive": float(
            np.mean(samples > 0)
        ),
        "users_compared": int(n),
        "bootstrap_iterations": BOOTSTRAP_ITERATIONS
    }


# ============================================================
# MAIN
# ============================================================

def main():

    section(
        "STREAMSENSE 2.0 | FINAL LOCKED TEST EVALUATION"
    )

    started = time.time()

    # --------------------------------------------------------
    # 1. Load datasets
    # --------------------------------------------------------

    print("[1/8] Loading datasets")

    train = pd.read_csv(DATA / "train.csv")
    validation = pd.read_csv(DATA / "validation.csv")
    test = pd.read_csv(DATA / "test.csv")
    movies = pd.read_csv(DATA / "movies.csv")

    for frame in [train, validation, test, movies]:

        if "user_id" in frame.columns:
            frame["user_id"] = frame["user_id"].astype(int)

        if "movie_id" in frame.columns:
            frame["movie_id"] = frame["movie_id"].astype(int)

    # --------------------------------------------------------
    # 2. Build final training population
    # --------------------------------------------------------

    print("[2/8] Building final train + validation population")

    training = pd.concat(
        [train, validation],
        ignore_index=True
    )

    duplicate_pairs = training.duplicated(
        subset=["user_id", "movie_id"]
    )

    if duplicate_pairs.any():

        raise AssertionError(
            "Duplicate user/movie interactions in training population."
        )

    user_ids = np.sort(
        training.user_id.unique()
    )

    movie_ids = np.sort(
        movies.movie_id.unique()
    )

    user_map = {
        int(user): index
        for index, user in enumerate(user_ids)
    }

    movie_map = {
        int(movie): index
        for index, movie in enumerate(movie_ids)
    }

    if not set(test.user_id.unique()).issubset(set(user_ids)):

        raise AssertionError(
            "Test contains users absent from training."
        )

    if not set(test.movie_id.unique()).issubset(set(movie_ids)):

        raise AssertionError(
            "Test contains movies absent from catalogue."
        )

    positive = training[
        training.rating >= THRESHOLD
    ]

    rows = positive.user_id.map(user_map).to_numpy()
    cols = positive.movie_id.map(movie_map).to_numpy()

    matrix = csr_matrix(
        (
            np.ones(len(positive), dtype=np.float32),
            (rows, cols)
        ),
        shape=(len(user_ids), len(movie_ids)),
        dtype=np.float32
    )

    seen = (
        training.groupby("user_id")["movie_id"]
        .apply(set)
        .to_dict()
    )

    positive_history = (
        positive.groupby("user_id")["movie_id"]
        .apply(list)
        .to_dict()
    )

    popularity_counts = (
        training.groupby("movie_id")
        .size()
        .to_dict()
    )

    popularity = np.array(
        [
            popularity_counts.get(int(movie), 0)
            for movie in movie_ids
        ],
        dtype=np.float32
    )

    print("Training interactions:", len(training))
    print("Training users:", len(user_ids))
    print("Positive interactions:", matrix.nnz)
    print("Catalogue:", len(movie_ids))

    # --------------------------------------------------------
    # 3. Prepare untouched test population
    # --------------------------------------------------------

    print("[3/8] Preparing final test population")

    relevant = (
        test[
            test.rating >= THRESHOLD
        ]
        .groupby("user_id")["movie_id"]
        .apply(set)
        .to_dict()
    )

    evaluated_users = np.array(
        sorted(relevant.keys()),
        dtype=int
    )

    if len(evaluated_users) == 0:
        raise ValueError("No relevant test interactions found.")

    print("Test rows:", len(test))
    print("Evaluation users:", len(evaluated_users))

    # --------------------------------------------------------
    # 4. Train locked SVD 32
    # --------------------------------------------------------

    print("[4/8] Training locked Binary SVD 32")

    model = TruncatedSVD(
        n_components=SVD_DIMENSIONS,
        n_iter=7,
        random_state=RANDOM_STATE
    )

    user_factors = model.fit_transform(matrix)

    movie_factors = model.components_.T

    scores = np.asarray(
        user_factors @ movie_factors.T,
        dtype=np.float32
    )

    if scores.shape != (
        len(user_ids),
        len(movie_ids)
    ):

        raise AssertionError(
            "Unexpected SVD score matrix dimensions."
        )

    svd_recommendations = generate_svd_recommendations(
        scores,
        evaluated_users,
        movie_ids,
        user_map,
        seen,
        popularity
    )

    validate_recommendations(
        svd_recommendations,
        evaluated_users,
        seen,
        movie_ids
    )

    svd_metrics = user_metrics(
        svd_recommendations,
        relevant,
        evaluated_users
    )

    svd_coverage = recommendation_coverage(
        svd_recommendations,
        len(movie_ids)
    )

    # Save final SVD model factors and their ID mappings.

    np.savez_compressed(
        ARTIFACTS / "svd32_final_model.npz",
        user_factors=user_factors.astype(np.float32),
        movie_factors=movie_factors.astype(np.float32),
        user_ids=user_ids,
        movie_ids=movie_ids,
        dimensions=np.array([SVD_DIMENSIONS]),
        threshold=np.array([THRESHOLD])
    )

    print(
        "SVD explained variance:",
        round(float(model.explained_variance_ratio_.sum()), 6)
    )

    # --------------------------------------------------------
    # 5. Build same-data CF control
    # --------------------------------------------------------

    print("[5/8] Building item-item CF control")

    item_user = matrix.T.tocsr()

    normalized_item_user = normalize(
        item_user,
        norm="l2",
        axis=1,
        copy=True
    )

    similarity_sparse = (
        normalized_item_user @ normalized_item_user.T
    )

    similarity = similarity_sparse.toarray().astype(
        np.float32
    )

    del similarity_sparse
    del normalized_item_user
    del item_user

    cf_recommendations = generate_cf_recommendations(
        similarity,
        evaluated_users,
        movie_ids,
        movie_map,
        positive_history,
        seen,
        popularity
    )

    validate_recommendations(
        cf_recommendations,
        evaluated_users,
        seen,
        movie_ids
    )

    cf_metrics = user_metrics(
        cf_recommendations,
        relevant,
        evaluated_users
    )

    cf_coverage = recommendation_coverage(
        cf_recommendations,
        len(movie_ids)
    )

    # Save the final CF similarity matrix.

    np.save(
        ARTIFACTS / "item_similarity_train_validation.npy",
        similarity
    )

    # --------------------------------------------------------
    # 6. Compare models on untouched test set
    # --------------------------------------------------------

    print("[6/8] Evaluating final test performance")

    model_metrics = {
        "binary_svd_32": svd_metrics,
        "item_item_cf": cf_metrics
    }

    coverage_results = {
        "binary_svd_32": svd_coverage,
        "item_item_cf": cf_coverage
    }

    comparison_rows = []

    for name, metrics in model_metrics.items():

        row = {
            "model": name,
            **metrics.mean().to_dict(),
            **coverage_results[name]
        }

        comparison_rows.append(row)

    comparison = pd.DataFrame(
        comparison_rows
    ).set_index("model")

    print("\nFINAL TEST METRICS")

    print(comparison.round(6).to_string())

    # --------------------------------------------------------
    # 7. Paired bootstrap
    # --------------------------------------------------------

    print("[7/8] Running paired test-set bootstrap")

    bootstrap_results = {}

    for index, metric in enumerate(METRICS):

        result = bootstrap_delta(
            svd_metrics[metric],
            cf_metrics[metric],
            seed=RANDOM_STATE + index
        )

        bootstrap_results[metric] = result

        print(
            "{} | delta={:.6f} | CI=[{:.6f}, {:.6f}] | "
            "P(positive)={:.3f}".format(
                metric,
                result["observed_mean_difference"],
                result["ci_95_lower"],
                result["ci_95_upper"],
                result["bootstrap_probability_positive"]
            )
        )

    # --------------------------------------------------------
    # 8. Save reports and metadata
    # --------------------------------------------------------

    print("[8/8] Saving final evaluation reports")

    comparison.to_csv(
        REPORTS / "final_test_model_comparison.csv"
    )

    per_user_rows = []

    for model_name, metrics in model_metrics.items():

        frame = metrics.copy()

        frame["user_id"] = frame.index
        frame["model"] = model_name

        per_user_rows.append(frame.reset_index(drop=True))

    per_user_frame = pd.concat(
        per_user_rows,
        ignore_index=True
    )

    per_user_frame.to_csv(
        REPORTS / "final_test_user_metrics.csv",
        index=False
    )

    metadata = {
        "experiment": "StreamSense Final Test Evaluation",
        "test_set_used": True,
        "test_set_used_for_tuning": False,
        "model_selection_completed_on_validation": True,
        "selected_model": "binary_svd_32",
        "comparison_model": "item_item_cf",
        "training_data": "train + validation",
        "evaluation_data": "test",
        "svd_dimensions": SVD_DIMENSIONS,
        "positive_rating_threshold": THRESHOLD,
        "ranking_cutoff": K,
        "training_users": int(len(user_ids)),
        "training_interactions": int(len(training)),
        "positive_training_interactions": int(matrix.nnz),
        "catalogue_size": int(len(movie_ids)),
        "evaluation_users": int(len(evaluated_users)),
        "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
        "bootstrap_method": "Paired user-level percentile bootstrap",
        "svd_explained_variance": float(
            model.explained_variance_ratio_.sum()
        ),
        "model_comparison": comparison.reset_index().to_dict(
            orient="records"
        ),
        "bootstrap_results": bootstrap_results,
        "coverage": coverage_results,
        "execution_time_seconds": float(
            time.time() - started
        ),
        "artifacts": [
            "svd32_final_model.npz",
            "item_similarity_train_validation.npy"
        ]
    }

    with open(
        REPORTS / "final_test_evaluation.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            indent=2
        )

    section("FINAL TEST EVALUATION COMPLETED")

    print(comparison.round(6).to_string())

    print("\nTest-set users:", len(evaluated_users))

    print("SVD dimensions:", SVD_DIMENSIONS)

    print("Test set used for tuning: NO")

    print("Recommendation integrity checks: PASSED")

    print("Execution time: {:.2f}s".format(
        time.time() - started
    ))

    print("\nReports:", REPORTS)
    print("Artifacts:", ARTIFACTS)


if __name__ == "__main__":
    main()
