import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed" / "v2"
FEATURES = ROOT / "data" / "features" / "v1"
REPORTS = ROOT / "reports" / "recommendations"
ARTIFACTS = ROOT / "artifacts" / "recommendation"

K = 10
THRESHOLD = 4.0
PRIOR = 20

WEIGHT_CONFIGS = {
    "hybrid_80_15_05": (0.80, 0.15, 0.05),
    "hybrid_75_20_05": (0.75, 0.20, 0.05),
    "hybrid_70_25_05": (0.70, 0.25, 0.05),
    "hybrid_65_25_10": (0.65, 0.25, 0.10),
    "hybrid_60_30_10": (0.60, 0.30, 0.10),
    "hybrid_90_10_00": (0.90, 0.10, 0.00),
}


def rank_normalise(values):
    values = np.asarray(values, dtype=np.float64)

    if len(values) <= 1:
        return np.ones(len(values), dtype=np.float32)

    ranks = rankdata(-values, method="average")

    return (
        1.0 - (ranks - 1) / (len(values) - 1)
    ).astype(np.float32)


def diversity(recommendations, genre_lookup):
    user_values = []

    for recs in recommendations.values():
        distances = []

        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                a = genre_lookup.get(recs[i], set())
                b = genre_lookup.get(recs[j], set())
                union = a | b

                if union:
                    distances.append(
                        1 - len(a & b) / len(union)
                    )

        if distances:
            user_values.append(float(np.mean(distances)))

    return float(np.mean(user_values)) if user_values else 0.0


def evaluate(recommendations, validation, movie_ids,
             popularity, genre_lookup):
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
        flags = [int(movie in actual) for movie in predicted]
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
            1 / np.log2(position + 2)
            for position in range(ideal)
        )

        ndcg.append(dcg / idcg if idcg else 0.0)

        running = 0
        ap = 0.0

        for position, flag in enumerate(flags, start=1):
            if flag:
                running += 1
                ap += running / position

        average_precision.append(
            ap / min(len(actual), K)
        )

    unique_movies = set()
    novelty = []

    total = sum(popularity.values())

    for recs in recommendations.values():
        for movie in recs:
            unique_movies.add(movie)
            count = popularity.get(movie, 0)

            if count > 0 and total > 0:
                novelty.append(-np.log2(count / total))

    return {
        "evaluated_users": len(relevant),
        "precision_at_10": float(np.mean(precision)),
        "recall_at_10": float(np.mean(recall)),
        "ndcg_at_10": float(np.mean(ndcg)),
        "map_at_10": float(np.mean(average_precision)),
        "hit_rate_at_10": float(np.mean(hit_rate)),
        "catalogue_coverage": len(unique_movies) / len(movie_ids),
        "unique_recommended_movies": len(unique_movies),
        "intra_list_diversity": diversity(
            recommendations, genre_lookup
        ),
        "average_novelty_bits": (
            float(np.mean(novelty)) if novelty else 0.0
        )
    }


def main():
    print("=" * 70)
    print("STREAMSENSE 2.0 | CONTENT V2 + HYBRID OPTIMISATION")
    print("=" * 70)

    print("[1/6] Loading datasets and existing model artifacts")

    train = pd.read_csv(DATA / "train.csv")
    validation = pd.read_csv(DATA / "validation.csv")
    preferences = pd.read_csv(
        FEATURES / "user_genre_preferences.csv"
    )
    movie_genres = pd.read_csv(
        FEATURES / "movie_genres.csv"
    )

    with open(
        ARTIFACTS / "genre_index.json",
        encoding="utf-8"
    ) as f:
        index = json.load(f)

    user_ids = np.array(index["user_ids"], dtype=int)
    movie_ids = np.array(index["movie_ids"], dtype=int)
    genres = index["genres"]

    movie_matrix = np.load(
        ARTIFACTS / "movie_genre_matrix.npy"
    )
    similarity = np.load(
        ARTIFACTS / "item_similarity.npy"
    )

    assert movie_matrix.shape == (len(movie_ids), len(genres))
    assert similarity.shape == (len(movie_ids), len(movie_ids))

    print("Users:", len(user_ids))
    print("Movies:", len(movie_ids))
    print("Genres:", len(genres))

    user_map = {int(u): i for i, u in enumerate(user_ids)}
    movie_map = {int(m): i for i, m in enumerate(movie_ids)}
    genre_map = {g: i for i, g in enumerate(genres)}

    print("[2/6] Learning relative user genre preferences")

    user_stats = train.groupby("user_id")["rating"].agg(
        user_mean="mean",
        positive_rate=lambda x: float((x >= THRESHOLD).mean())
    )

    user_genre = np.zeros(
        (len(user_ids), len(genres)),
        dtype=np.float32
    )

    for row in preferences.itertuples(index=False):
        user = int(row.user_id)
        genre = str(row.genre)

        if user not in user_map or genre not in genre_map:
            continue

        if user not in user_stats.index:
            continue

        user_mean = float(user_stats.loc[user, "user_mean"])
        user_positive = float(
            user_stats.loc[user, "positive_rate"]
        )

        count = float(row.genre_rating_count)
        genre_mean = float(row.average_genre_rating)
        genre_positive = float(row.positive_rating_rate)

        rating_lift = (genre_mean - user_mean) / 4.0
        positive_lift = genre_positive - user_positive

        relative_preference = (
            0.5 * rating_lift
            + 0.5 * positive_lift
        )

        confidence = count / (count + PRIOR)

        user_genre[
            user_map[user], genre_map[genre]
        ] = relative_preference * confidence

    genre_counts = movie_matrix.sum(axis=1)
    genre_counts[genre_counts == 0] = 1.0

    content_scores = (
        user_genre @ movie_matrix.T
    ) / genre_counts.reshape(1, -1)

    print("Personalised genre preference matrix:", user_genre.shape)
    print("Content score matrix:", content_scores.shape)

    print("[3/6] Preparing user histories and catalogue statistics")

    train["user_id"] = train["user_id"].astype(int)
    train["movie_id"] = train["movie_id"].astype(int)

    seen = (
        train.groupby("user_id")["movie_id"]
        .apply(set)
        .to_dict()
    )

    positive_history = (
        train[train.rating >= THRESHOLD]
        .groupby("user_id")["movie_id"]
        .apply(list)
        .to_dict()
    )

    popularity = (
        train.groupby("movie_id").size().to_dict()
    )

    popularity_array = np.array(
        [popularity.get(int(m), 0) for m in movie_ids],
        dtype=np.float32
    )

    genre_lookup = {}

    for row in movie_genres.itertuples(index=False):
        genre_lookup.setdefault(int(row.movie_id), set()).add(
            str(row.genre)
        )

    print("[4/6] Generating collaborative, content and hybrid models")

    recommendations = {
        name: {} for name in [
            "content_v2",
            "item_item_cf_control"
        ] + list(WEIGHT_CONFIGS.keys())
    }

    started = time.time()

    for user_number, user_id in enumerate(user_ids):
        user_id = int(user_id)
        rated = seen.get(user_id, set())

        candidate_mask = np.array(
            [int(m) not in rated for m in movie_ids],
            dtype=bool
        )

        candidate_indices = np.flatnonzero(candidate_mask)
        candidates = movie_ids[candidate_mask]

        if len(candidates) == 0:
            continue

        history = positive_history.get(user_id, [])

        history_indices = [
            movie_map[m]
            for m in history
            if m in movie_map
        ]

        if history_indices:
            cf_vector = similarity[history_indices].sum(axis=0)
        else:
            cf_vector = np.zeros(
                len(movie_ids), dtype=np.float32
            )

        cf_rank = rank_normalise(
            cf_vector[candidate_mask]
        )

        content_vector = content_scores[user_map[user_id]]

        content_rank = rank_normalise(
            content_vector[candidate_mask]
        )

        popularity_rank = rank_normalise(
            popularity_array[candidate_mask]
        )

        def select(scores):
            order = np.lexsort((candidates, -scores))
            return [int(x) for x in candidates[order[:K]]]

        recommendations["content_v2"][user_id] = select(
            content_vector[candidate_mask]
        )

        recommendations["item_item_cf_control"][user_id] = select(
            cf_vector[candidate_mask]
        )

        for name, weights in WEIGHT_CONFIGS.items():
            cf_weight, content_weight, popularity_weight = weights

            fused = (
                cf_weight * cf_rank
                + content_weight * content_rank
                + popularity_weight * popularity_rank
            )

            recommendations[name][user_id] = select(fused)

        if (user_number + 1) % 1000 == 0:
            print(
                "  Processed {}/{} users".format(
                    user_number + 1, len(user_ids)
                )
            )

    print("Generation time: {:.1f}s".format(time.time() - started))

    print("[5/6] Evaluating all configurations")

    results = {}

    for name, recs in recommendations.items():
        results[name] = evaluate(
            recs,
            validation,
            movie_ids,
            popularity,
            genre_lookup
        )

        print(
            "{} | Precision@10={:.5f} | NDCG@10={:.5f} | "
            "Hit Rate={:.4f} | Coverage={:.4f}".format(
                name,
                results[name]["precision_at_10"],
                results[name]["ndcg_at_10"],
                results[name]["hit_rate_at_10"],
                results[name]["catalogue_coverage"]
            )
        )

    print("[6/6] Saving results and corrected model artifacts")

    comparison = pd.DataFrame.from_dict(
        results, orient="index"
    )
    comparison.index.name = "model"

    comparison.to_csv(
        REPORTS / "content_hybrid_optimisation.csv"
    )

    np.save(
        ARTIFACTS / "user_genre_preferences_v2.npy",
        user_genre
    )
    np.save(
        ARTIFACTS / "content_scores_v2.npy",
        content_scores
    )

    with open(
        REPORTS / "content_hybrid_optimisation.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump({
            "experiment": "Relative Genre Preference and Hybrid Weight Search",
            "relevance_threshold": THRESHOLD,
            "ranking_cutoff": K,
            "test_set_used": False,
            "prior": PRIOR,
            "weight_configurations": {
                name: list(weights)
                for name, weights in WEIGHT_CONFIGS.items()
            },
            "metrics": results
        }, f, indent=2)

    print("\n" + "=" * 70)
    print("CONTENT V2 + HYBRID OPTIMISATION COMPLETED")
    print("=" * 70)
    print(comparison.round(5).to_string())
    print("\nReports:", REPORTS)
    print("Artifacts:", ARTIFACTS)
    print("Test set used: NO")


if __name__ == "__main__":
    main()
