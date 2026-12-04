import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed" / "v2"
REPORTS = ROOT / "reports" / "recommendations"
ARTIFACTS = ROOT / "artifacts" / "recommendation"

K = 10
THRESHOLD = 4.0
DIMENSIONS = [32, 64]
RANDOM_STATE = 42

REPORTS.mkdir(parents=True, exist_ok=True)
ARTIFACTS.mkdir(parents=True, exist_ok=True)


def section(message):
    print("\n" + "=" * 70)
    print(message)
    print("=" * 70)


def evaluate(recommendations, validation, movie_ids,
             popularity_counts, genre_lookup):

    relevant = (
        validation[validation.rating >= THRESHOLD]
        .groupby("user_id")["movie_id"]
        .apply(set)
        .to_dict()
    )

    precision = []
    recall = []
    ndcg = []
    average_precision = []
    hit_rate = []

    for user_id, actual in relevant.items():
        predicted = recommendations.get(int(user_id), [])[:K]

        flags = [
            int(movie in actual)
            for movie in predicted
        ]

        hits = sum(flags)

        precision.append(hits / K)
        recall.append(hits / len(actual))
        hit_rate.append(float(hits > 0))

        dcg = sum(
            flag / np.log2(position + 2)
            for position, flag in enumerate(flags)
        )

        ideal = min(len(actual), K)
        idcg = sum(
            1.0 / np.log2(position + 2)
            for position in range(ideal)
        )

        ndcg.append(dcg / idcg if idcg else 0.0)

        cumulative = 0
        ap = 0.0

        for position, flag in enumerate(flags, start=1):
            if flag:
                cumulative += 1
                ap += cumulative / position

        average_precision.append(
            ap / min(len(actual), K)
        )

    unique_movies = set()
    novelty = []
    total = sum(popularity_counts.values())

    for recs in recommendations.values():
        for movie in recs:
            unique_movies.add(movie)
            count = popularity_counts.get(movie, 0)

            if count > 0 and total > 0:
                novelty.append(-np.log2(count / total))

    diversity_values = []

    for recs in recommendations.values():
        distances = []

        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                a = genre_lookup.get(recs[i], set())
                b = genre_lookup.get(recs[j], set())
                union = a | b

                if union:
                    distances.append(
                        1.0 - len(a & b) / len(union)
                    )

        if distances:
            diversity_values.append(float(np.mean(distances)))

    return {
        "evaluated_users": len(relevant),
        "precision_at_10": float(np.mean(precision)),
        "recall_at_10": float(np.mean(recall)),
        "ndcg_at_10": float(np.mean(ndcg)),
        "map_at_10": float(np.mean(average_precision)),
        "hit_rate_at_10": float(np.mean(hit_rate)),
        "catalogue_coverage": len(unique_movies) / len(movie_ids),
        "unique_recommended_movies": len(unique_movies),
        "intra_list_diversity": (
            float(np.mean(diversity_values))
            if diversity_values else 0.0
        ),
        "average_novelty_bits": (
            float(np.mean(novelty)) if novelty else 0.0
        )
    }


def build_recommendations(
    model_name,
    scores,
    user_ids,
    movie_ids,
    seen,
    popularity_array
):
    results = {}

    for index, user_id in enumerate(user_ids):
        rated = seen.get(int(user_id), set())

        mask = np.array(
            [int(movie) not in rated for movie in movie_ids],
            dtype=bool
        )

        candidates = movie_ids[mask]
        candidate_scores = scores[index, mask]

        # Popularity is used only to break score ties.
        tie_break = popularity_array[mask]

        order = np.lexsort((
            candidates,
            -tie_break,
            -candidate_scores
        ))

        results[int(user_id)] = [
            int(movie)
            for movie in candidates[order[:K]]
        ]

        if (index + 1) % 1000 == 0:
            print(
                "  {}: {}/{} users".format(
                    model_name, index + 1, len(user_ids)
                )
            )

    return results


def main():
    section("STREAMSENSE 2.0 | MATRIX FACTORISATION")

    print("[1/6] Loading canonical training and validation datasets")

    train = pd.read_csv(DATA / "train.csv")
    validation = pd.read_csv(DATA / "validation.csv")
    movies = pd.read_csv(DATA / "movies.csv")
    movie_genres = pd.read_csv(
        ROOT / "data" / "features" / "v1" / "movie_genres.csv"
    )

    train["user_id"] = train["user_id"].astype(int)
    train["movie_id"] = train["movie_id"].astype(int)
    validation["user_id"] = validation["user_id"].astype(int)
    validation["movie_id"] = validation["movie_id"].astype(int)
    movies["movie_id"] = movies["movie_id"].astype(int)

    user_ids = np.sort(train.user_id.unique())
    movie_ids = np.sort(movies.movie_id.unique())

    user_map = {int(u): i for i, u in enumerate(user_ids)}
    movie_map = {int(m): i for i, m in enumerate(movie_ids)}

    print("Training interactions:", len(train))
    print("Validation interactions:", len(validation))
    print("Users:", len(user_ids))
    print("Movies:", len(movie_ids))

    print("[2/6] Building sparse user-item interaction matrices")

    positive = train[train.rating >= THRESHOLD]

    rows = positive.user_id.map(user_map).to_numpy()
    cols = positive.movie_id.map(movie_map).to_numpy()

    binary_matrix = csr_matrix(
        (
            np.ones(len(positive), dtype=np.float32),
            (rows, cols)
        ),
        shape=(len(user_ids), len(movie_ids)),
        dtype=np.float32
    )

    weighted_values = (
        positive.rating.to_numpy(dtype=np.float32) - 3.0
    )

    weighted_matrix = csr_matrix(
        (weighted_values, (rows, cols)),
        shape=(len(user_ids), len(movie_ids)),
        dtype=np.float32
    )

    print("Binary matrix:", binary_matrix.shape)
    print("Positive interactions:", binary_matrix.nnz)
    print("Weighted matrix:", weighted_matrix.shape)

    print("[3/6] Preparing evaluation metadata")

    seen = (
        train.groupby("user_id")["movie_id"]
        .apply(set)
        .to_dict()
    )

    popularity_counts = (
        train.groupby("movie_id").size().to_dict()
    )

    popularity_array = np.array([
        popularity_counts.get(int(movie), 0)
        for movie in movie_ids
    ], dtype=np.float32)

    genre_lookup = {}

    for row in movie_genres.itertuples(index=False):
        genre_lookup.setdefault(int(row.movie_id), set()).add(
            str(row.genre)
        )

    results = {}
    model_artifacts = {}

    print("[4/6] Training latent-factor models")

    experiments = [
        ("binary", binary_matrix),
        ("weighted", weighted_matrix)
    ]

    for signal_name, matrix in experiments:
        for dimensions in DIMENSIONS:
            model_name = "{}_svd_{}".format(
                signal_name, dimensions
            )

            print("\nTraining:", model_name)

            started = time.time()

            model = TruncatedSVD(
                n_components=dimensions,
                n_iter=7,
                random_state=RANDOM_STATE
            )

            user_factors = model.fit_transform(matrix)
            movie_factors = model.components_.T

            print(
                "  Fit time: {:.1f}s".format(
                    time.time() - started
                )
            )

            print(
                "  Explained variance ratio: {:.5f}".format(
                    model.explained_variance_ratio_.sum()
                )
            )

            print(
                "  User factors:", user_factors.shape
            )
            print(
                "  Movie factors:", movie_factors.shape
            )

            scores = np.asarray(
                user_factors @ movie_factors.T,
                dtype=np.float32
            )

            print("  Generating recommendations")

            recommendations = build_recommendations(
                model_name,
                scores,
                user_ids,
                movie_ids,
                seen,
                popularity_array
            )

            metrics = evaluate(
                recommendations,
                validation,
                movie_ids,
                popularity_counts,
                genre_lookup
            )

            metrics["explained_variance_ratio"] = float(
                model.explained_variance_ratio_.sum()
            )

            metrics["latent_dimensions"] = dimensions
            metrics["interaction_signal"] = signal_name

            results[model_name] = metrics

            print("\n  {} RESULTS".format(model_name.upper()))

            for key, value in metrics.items():
                if isinstance(value, float):
                    print("  {:28s} {:.6f}".format(key, value))
                else:
                    print("  {:28s} {}".format(key, value))

            # Save factors for later serving and hybrid experiments.
            np.save(
                ARTIFACTS / "{}_user_factors.npy".format(model_name),
                user_factors.astype(np.float32)
            )

            np.save(
                ARTIFACTS / "{}_movie_factors.npy".format(model_name),
                movie_factors.astype(np.float32)
            )

            model_artifacts[model_name] = {
                "dimensions": dimensions,
                "signal": signal_name,
                "explained_variance_ratio": float(
                    model.explained_variance_ratio_.sum()
                )
            }

            del scores
            del user_factors
            del movie_factors
            del model

    print("[5/6] Loading item-item CF control")

    similarity_path = ARTIFACTS / "item_similarity.npy"

    if not similarity_path.exists():
        raise FileNotFoundError(
            "Missing item_similarity.npy. Run the baseline model first."
        )

    similarity = np.load(similarity_path)

    positive_history = (
        train[train.rating >= THRESHOLD]
        .groupby("user_id")["movie_id"]
        .apply(list)
        .to_dict()
    )

    cf_recommendations = {}

    for index, user_id in enumerate(user_ids):
        history = positive_history.get(int(user_id), [])

        history_indices = [
            movie_map[m]
            for m in history
            if m in movie_map
        ]

        if history_indices:
            cf_scores = similarity[history_indices].sum(axis=0)
        else:
            cf_scores = np.zeros(
                len(movie_ids), dtype=np.float32
            )

        rated = seen.get(int(user_id), set())

        mask = np.array(
            [int(m) not in rated for m in movie_ids],
            dtype=bool
        )

        candidates = movie_ids[mask]
        candidate_scores = cf_scores[mask]

        order = np.lexsort((
            candidates,
            -popularity_array[mask],
            -candidate_scores
        ))

        cf_recommendations[int(user_id)] = [
            int(m) for m in candidates[order[:K]]
        ]

    cf_metrics = evaluate(
        cf_recommendations,
        validation,
        movie_ids,
        popularity_counts,
        genre_lookup
    )

    results["item_item_cf_control"] = cf_metrics

    print("[6/6] Saving experiment results")

    comparison = pd.DataFrame.from_dict(
        results, orient="index"
    )
    comparison.index.name = "model"

    comparison.to_csv(
        REPORTS / "matrix_factorisation_comparison.csv"
    )

    with open(
        REPORTS / "matrix_factorisation_experiment.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump({
            "experiment": "Matrix Factorisation Benchmark",
            "method": "Truncated SVD",
            "relevance_threshold": THRESHOLD,
            "ranking_cutoff": K,
            "test_set_used": False,
            "random_state": RANDOM_STATE,
            "models": results,
            "artifacts": model_artifacts
        }, f, indent=2)

    print("\n" + "=" * 70)
    print("STREAMSENSE 2.0 | MATRIX FACTORISATION RESULTS")
    print("=" * 70)

    print(comparison.round(5).to_string())

    print("\nReports:", REPORTS)
    print("Artifacts:", ARTIFACTS)
    print("\nTest set used: NO")


if __name__ == "__main__":
    main()
