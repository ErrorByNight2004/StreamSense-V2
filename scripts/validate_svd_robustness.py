
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

warnings.filterwarnings("ignore")

# ============================================================
# STREAMSENSE 2.0
# SVD DIMENSION ROBUSTNESS + PAIRED MODEL SELECTION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed" / "v2"
ARTIFACTS = ROOT / "artifacts" / "recommendation"
REPORTS = ROOT / "reports" / "recommendations"

REPORTS.mkdir(parents=True, exist_ok=True)

K = 10
THRESHOLD = 4.0

DIMENSIONS = [16, 24, 32, 40, 48, 64]

BOOTSTRAP_ITERATIONS = 2000
RANDOM_STATE = 42

SEGMENTS = [
    "low_activity",
    "medium_activity",
    "high_activity"
]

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
            "Recommendation user IDs do not match evaluation users."
        )

    for user_id, recs in recommendations.items():

        if len(recs) != K:
            raise AssertionError(
                "User {} received {} recommendations instead of {}."
                .format(user_id, len(recs), K)
            )

        if len(recs) != len(set(recs)):
            raise AssertionError(
                "Duplicate recommendations for user {}.".format(user_id)
            )

        if not set(recs).issubset(catalogue):
            raise AssertionError(
                "Unknown movie recommended to user {}.".format(user_id)
            )

        previously_seen = seen.get(int(user_id), set())

        if set(recs) & previously_seen:
            raise AssertionError(
                "Previously rated movie recommended to user {}."
                .format(user_id)
            )


# ============================================================
# SVD RECOMMENDATIONS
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

        # Always map to the actual row in the complete SVD matrix.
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
                "  Recommendations generated: {}/{}".format(
                    position + 1,
                    len(evaluated_users)
                )
            )

    return recommendations


# ============================================================
# ITEM-ITEM COLLABORATIVE FILTERING
# ============================================================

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

    for user_id in evaluated_users:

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

    return recommendations


# ============================================================
# PAIRED USER-LEVEL BOOTSTRAP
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
            "Bootstrap inputs contain different users or ordering."
        )

    model_array = model_values.to_numpy(dtype=float)
    control_array = control_values.to_numpy(dtype=float)

    differences = model_array - control_array

    n = len(differences)

    if n == 0:
        raise ValueError("No users available for bootstrap.")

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
        "users_compared": n,
        "bootstrap_iterations": BOOTSTRAP_ITERATIONS
    }


def compare_models_paired(
    model_a,
    model_b,
    model_a_name,
    model_b_name,
    segment_map=None,
    segment_name=None,
    seed=RANDOM_STATE
):

    model_a = model_a.sort_index()
    model_b = model_b.sort_index()

    if not model_a.index.equals(model_b.index):

        raise AssertionError(
            "Models do not contain identical evaluation users."
        )

    if segment_map is not None:

        selected_ids = [
            int(user_id)
            for user_id in model_a.index
            if segment_map.get(int(user_id)) == segment_name
        ]

        model_a = model_a.loc[selected_ids]
        model_b = model_b.loc[selected_ids]

    if len(model_a) == 0:
        raise ValueError("No users available for comparison.")

    results = []

    for index, metric in enumerate(METRICS):

        result = bootstrap_delta(
            model_a[metric],
            model_b[metric],
            seed=seed + index
        )

        results.append({
            "model_a": model_a_name,
            "model_b": model_b_name,
            "segment": segment_name or "all_users",
            "metric": metric,
            **result
        })

    return results


# ============================================================
# USER ACTIVITY SEGMENTS
# ============================================================

def build_activity_segments(train):

    activity_counts = train.groupby("user_id").size()

    segment_map = {}

    for user_id, count in activity_counts.items():

        if count <= 50:
            segment = "low_activity"

        elif count <= 150:
            segment = "medium_activity"

        else:
            segment = "high_activity"

        segment_map[int(user_id)] = segment

    return segment_map


def calculate_segment_metrics(
    model_metrics,
    segment_map
):

    results = {}

    for model_name, metrics in model_metrics.items():

        for segment in SEGMENTS:

            ids = [
                user_id
                for user_id in metrics.index
                if segment_map.get(int(user_id)) == segment
            ]

            if not ids:
                continue

            subset = metrics.loc[ids]

            results[
                model_name + "_" + segment
            ] = {
                "model": model_name,
                "segment": segment,
                "users": len(ids),
                "precision_at_10": float(
                    subset.precision_at_10.mean()
                ),
                "recall_at_10": float(
                    subset.recall_at_10.mean()
                ),
                "ndcg_at_10": float(
                    subset.ndcg_at_10.mean()
                ),
                "map_at_10": float(
                    subset.map_at_10.mean()
                ),
                "hit_rate_at_10": float(
                    subset.hit_rate_at_10.mean()
                )
            }

    return results


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    section(
        "STREAMSENSE 2.0 | SVD DIMENSION ROBUSTNESS "
        "+ PAIRED MODEL SELECTION"
    )

    # --------------------------------------------------------
    # 1. Load canonical datasets
    # --------------------------------------------------------

    print("[1/9] Loading canonical datasets")

    train = pd.read_csv(DATA / "train.csv")
    validation = pd.read_csv(DATA / "validation.csv")
    movies = pd.read_csv(DATA / "movies.csv")

    for frame in [train, validation, movies]:

        if "user_id" in frame.columns:
            frame["user_id"] = frame["user_id"].astype(int)

        if "movie_id" in frame.columns:
            frame["movie_id"] = frame["movie_id"].astype(int)

    user_ids = np.sort(train.user_id.unique())
    movie_ids = np.sort(movies.movie_id.unique())

    user_map = {
        int(user): index
        for index, user in enumerate(user_ids)
    }

    movie_map = {
        int(movie): index
        for index, movie in enumerate(movie_ids)
    }

    if len(user_map) != len(user_ids):
        raise AssertionError("Duplicate user mapping.")

    if len(movie_map) != len(movie_ids):
        raise AssertionError("Duplicate movie mapping.")

    positive = train[
        train.rating >= THRESHOLD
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

    print("Training users:", len(user_ids))
    print("Catalogue:", len(movie_ids))
    print("Positive interactions:", matrix.nnz)

    # --------------------------------------------------------
    # 2. Prepare common evaluation population
    # --------------------------------------------------------

    print("[2/9] Preparing common evaluation population")

    relevant = (
        validation[
            validation.rating >= THRESHOLD
        ]
        .groupby("user_id")["movie_id"]
        .apply(set)
        .to_dict()
    )

    evaluated_users = np.array(
        sorted(relevant.keys()),
        dtype=int
    )

    seen = (
        train.groupby("user_id")["movie_id"]
        .apply(set)
        .to_dict()
    )

    positive_history = (
        positive.groupby("user_id")["movie_id"]
        .apply(list)
        .to_dict()
    )

    popularity_counts = (
        train.groupby("movie_id")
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

    print("Evaluation users:", len(evaluated_users))

    if not set(evaluated_users).issubset(set(user_ids)):
        raise AssertionError(
            "Evaluation contains users absent from training."
        )

    # --------------------------------------------------------
    # 3. Build CF control
    # --------------------------------------------------------

    print("[3/9] Building collaborative filtering control")

    similarity_path = ARTIFACTS / "item_similarity.npy"

    if not similarity_path.exists():

        raise FileNotFoundError(
            "Missing item_similarity.npy"
        )

    similarity = np.load(similarity_path)

    if similarity.shape != (
        len(movie_ids),
        len(movie_ids)
    ):

        raise AssertionError(
            "Item similarity matrix dimensions do not match catalogue."
        )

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

    cf_user_metrics = user_metrics(
        cf_recommendations,
        relevant,
        evaluated_users
    )

    cf_coverage = recommendation_coverage(
        cf_recommendations,
        len(movie_ids)
    )

    print(
        "CF NDCG@10:",
        round(cf_user_metrics.ndcg_at_10.mean(), 6)
    )

    # --------------------------------------------------------
    # 4. Train and evaluate SVD dimensions
    # --------------------------------------------------------

    print("[4/9] Training and evaluating SVD dimensions")

    model_metrics = {
        "item_item_cf_control": cf_user_metrics
    }

    coverage_results = {
        "item_item_cf_control": cf_coverage
    }

    explained_variance = {}
    execution_times = {}

    for dimensions in DIMENSIONS:

        name = "binary_svd_{}".format(dimensions)

        print("\nTraining:", name)

        started = time.time()

        model = TruncatedSVD(
            n_components=dimensions,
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
                "SVD score matrix has unexpected dimensions."
            )

        recommendations = generate_svd_recommendations(
            scores,
            evaluated_users,
            movie_ids,
            user_map,
            seen,
            popularity
        )

        validate_recommendations(
            recommendations,
            evaluated_users,
            seen,
            movie_ids
        )

        metrics = user_metrics(
            recommendations,
            relevant,
            evaluated_users
        )

        coverage = recommendation_coverage(
            recommendations,
            len(movie_ids)
        )

        model_metrics[name] = metrics
        coverage_results[name] = coverage

        explained_variance[name] = float(
            model.explained_variance_ratio_.sum()
        )

        execution_times[name] = float(
            time.time() - started
        )

        print("Precision@10:", round(
            metrics.precision_at_10.mean(), 6
        ))

        print("Recall@10:", round(
            metrics.recall_at_10.mean(), 6
        ))

        print("NDCG@10:", round(
            metrics.ndcg_at_10.mean(), 6
        ))

        print("MAP@10:", round(
            metrics.map_at_10.mean(), 6
        ))

        print("Hit Rate@10:", round(
            metrics.hit_rate_at_10.mean(), 6
        ))

        print("Coverage:", round(
            coverage["catalogue_coverage"], 6
        ))

        print("Explained variance:", round(
            explained_variance[name], 6
        ))

        print("Time: {:.1f}s".format(
            execution_times[name]
        ))

        del scores
        del user_factors
        del movie_factors
        del model
        del recommendations

    # --------------------------------------------------------
    # 5. User activity segmentation
    # --------------------------------------------------------

    print("[5/9] Analysing user activity segments")

    segment_map = build_activity_segments(train)

    segment_results = calculate_segment_metrics(
        model_metrics,
        segment_map
    )

    for key, value in segment_results.items():

        print(
            "{} | users={} | NDCG={:.5f} | Recall={:.5f}".format(
                key,
                value["users"],
                value["ndcg_at_10"],
                value["recall_at_10"]
            )
        )

    # --------------------------------------------------------
    # 6. Paired bootstrap comparisons
    # --------------------------------------------------------

    print("[6/9] Running paired bootstrap comparisons")

    svd32_metrics = model_metrics["binary_svd_32"]
    svd40_metrics = model_metrics["binary_svd_40"]

    # SVD 32 versus CF

    print("\nSVD 32 versus item-item CF")

    cf_comparison = compare_models_paired(
        svd32_metrics,
        cf_user_metrics,
        "binary_svd_32",
        "item_item_cf_control",
        seed=RANDOM_STATE
    )

    bootstrap_results = {}

    for result in cf_comparison:

        bootstrap_results[
            "svd32_vs_cf_" + result["metric"]
        ] = result

        print(
            "{} | delta={:.6f} | CI=[{:.6f}, {:.6f}] | "
            "P(positive)={:.3f}".format(
                result["metric"],
                result["observed_mean_difference"],
                result["ci_95_lower"],
                result["ci_95_upper"],
                result["bootstrap_probability_positive"]
            )
        )

    # SVD 32 versus SVD 40

    print("\nSVD 32 versus SVD 40")

    paired_comparison = compare_models_paired(
        svd32_metrics,
        svd40_metrics,
        "binary_svd_32",
        "binary_svd_40",
        seed=RANDOM_STATE + 100
    )

    for result in paired_comparison:

        bootstrap_results[
            "svd32_vs_svd40_" + result["metric"]
        ] = result

        print(
            "{} | delta={:.6f} | CI=[{:.6f}, {:.6f}] | "
            "P(positive)={:.3f}".format(
                result["metric"],
                result["observed_mean_difference"],
                result["ci_95_lower"],
                result["ci_95_upper"],
                result["bootstrap_probability_positive"]
            )
        )

    # Segment-level comparisons

    print("\nActivity-segment paired comparisons")

    segment_bootstrap_results = []

    for segment_index, segment in enumerate(SEGMENTS):

        results = compare_models_paired(
            svd32_metrics,
            svd40_metrics,
            "binary_svd_32",
            "binary_svd_40",
            segment_map=segment_map,
            segment_name=segment,
            seed=RANDOM_STATE + 200 + segment_index * 10
        )

        segment_bootstrap_results.extend(results)

        print("\nSegment:", segment)

        for result in results:

            print(
                "{} | delta={:.6f} | CI=[{:.6f}, {:.6f}] | "
                "P(positive)={:.3f}".format(
                    result["metric"],
                    result["observed_mean_difference"],
                    result["ci_95_lower"],
                    result["ci_95_upper"],
                    result["bootstrap_probability_positive"]
                )
            )

    # --------------------------------------------------------
    # 7. Coverage trade-off and model selection
    # --------------------------------------------------------

    print("[7/9] Analysing coverage and model-selection trade-off")

    coverage32 = coverage_results["binary_svd_32"]
    coverage40 = coverage_results["binary_svd_40"]

    coverage_comparison = {
        "svd32_unique_movies": coverage32[
            "unique_recommended_movies"
        ],
        "svd40_unique_movies": coverage40[
            "unique_recommended_movies"
        ],
        "svd32_catalogue_coverage": coverage32[
            "catalogue_coverage"
        ],
        "svd40_catalogue_coverage": coverage40[
            "catalogue_coverage"
        ],
        "coverage_difference_percentage_points": (
            coverage40["catalogue_coverage"]
            - coverage32["catalogue_coverage"]
        ) * 100
    }

    print(
        "SVD 32 coverage:",
        round(coverage32["catalogue_coverage"] * 100, 3),
        "%"
    )

    print(
        "SVD 40 coverage:",
        round(coverage40["catalogue_coverage"] * 100, 3),
        "%"
    )

    print(
        "Coverage difference:",
        round(
            coverage_comparison[
                "coverage_difference_percentage_points"
            ],
            3
        ),
        "percentage points"
    )

    ndcg_result = next(
        result for result in paired_comparison
        if result["metric"] == "ndcg_at_10"
    )

    recall_result = next(
        result for result in paired_comparison
        if result["metric"] == "recall_at_10"
    )

    if ndcg_result["ci_95_lower"] > 0:

        ndcg_interpretation = (
            "SVD 32 has a positive NDCG advantage over SVD 40."
        )

    elif ndcg_result["ci_95_upper"] < 0:

        ndcg_interpretation = (
            "SVD 40 has a positive NDCG advantage over SVD 32."
        )

    else:

        ndcg_interpretation = (
            "No clear NDCG difference established."
        )

    if recall_result["ci_95_lower"] > 0:

        recall_interpretation = (
            "SVD 32 has a positive Recall advantage over SVD 40."
        )

    elif recall_result["ci_95_upper"] < 0:

        recall_interpretation = (
            "SVD 40 has a positive Recall advantage over SVD 32."
        )

    else:

        recall_interpretation = (
            "No clear Recall difference established."
        )

    selection_summary = {
        "preferred_candidate": "binary_svd_32",
        "selection_status": "provisional",
        "ndcg_interpretation": ndcg_interpretation,
        "recall_interpretation": recall_interpretation,
        "reason": (
            "The final choice must balance ranking quality, "
            "catalogue coverage, segment performance and "
            "operational complexity."
        )
    }

    print("\nPreliminary interpretation")
    print(ndcg_interpretation)
    print(recall_interpretation)

    # --------------------------------------------------------
    # 8. Export comparison reports
    # --------------------------------------------------------

    print("[8/9] Exporting experiment reports")

    comparison_rows = []

    for name, metrics in model_metrics.items():

        row = {
            "model": name,
            **metrics.mean().to_dict(),
            **coverage_results[name]
        }

        if name in explained_variance:
            row["explained_variance"] = explained_variance[name]
        else:
            row["explained_variance"] = None

        if name in execution_times:
            row["execution_time_seconds"] = execution_times[name]
        else:
            row["execution_time_seconds"] = None

        comparison_rows.append(row)

    comparison = pd.DataFrame(
        comparison_rows
    ).set_index("model")

    comparison.to_csv(
        REPORTS / "svd_robustness_comparison.csv"
    )

    segment_frame = pd.DataFrame(
        list(segment_results.values())
    )

    segment_frame.to_csv(
        REPORTS / "svd_activity_segment_comparison.csv",
        index=False
    )

    pd.DataFrame(paired_comparison).to_csv(
        REPORTS / "svd32_vs_svd40_bootstrap.csv",
        index=False
    )

    pd.DataFrame(segment_bootstrap_results).to_csv(
        REPORTS / "svd32_vs_svd40_segment_bootstrap.csv",
        index=False
    )

    pd.DataFrame(cf_comparison).to_csv(
        REPORTS / "svd32_vs_cf_bootstrap.csv",
        index=False
    )

    with open(
        REPORTS / "svd32_vs_svd40_coverage.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            coverage_comparison,
            f,
            indent=2
        )

    # --------------------------------------------------------
    # 9. Experiment metadata
    # --------------------------------------------------------

    print("[9/9] Saving experiment metadata")

    experiment = {
        "experiment": (
            "SVD Dimension Robustness and Paired Model Selection"
        ),
        "test_set_used": False,
        "evaluation_users": int(len(evaluated_users)),
        "training_users": int(len(user_ids)),
        "catalogue_size": int(len(movie_ids)),
        "positive_training_interactions": int(matrix.nnz),
        "dimensions": DIMENSIONS,
        "threshold": THRESHOLD,
        "ranking_cutoff": K,
        "random_state": RANDOM_STATE,
        "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
        "bootstrap_method": (
            "Paired user-level percentile bootstrap"
        ),
        "bootstrap_comparisons": {
            "svd32_vs_cf": cf_comparison,
            "svd32_vs_svd40": paired_comparison,
            "svd32_vs_svd40_by_segment": (
                segment_bootstrap_results
            )
        },
        "bootstrap_results": bootstrap_results,
        "activity_segments": segment_results,
        "coverage": coverage_results,
        "coverage_comparison": coverage_comparison,
        "explained_variance": explained_variance,
        "execution_times_seconds": execution_times,
        "model_selection": selection_summary
    }

    with open(
        REPORTS / "svd_robustness_experiment.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            experiment,
            f,
            indent=2
        )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    section("SVD ROBUSTNESS + MODEL SELECTION RESULTS")

    print(comparison.round(6).to_string())

    print("\nSVD 32 versus SVD 40 paired comparison")

    for result in paired_comparison:

        print(
            "{}: delta={:.6f}, CI=[{:.6f}, {:.6f}]".format(
                result["metric"],
                result["observed_mean_difference"],
                result["ci_95_lower"],
                result["ci_95_upper"]
            )
        )

    print("\nPreliminary selection:", selection_summary)

    print("\nReports:", REPORTS)

    print("Test set used: NO")

    print("All recommendation integrity checks passed.")


if __name__ == "__main__":
    main()
