import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed" / "v2"
FEATURES = ROOT / "data" / "features" / "v1"
REPORTS = ROOT / "reports" / "recommendations"
ARTIFACTS = ROOT / "artifacts" / "recommendation"

REPORTS.mkdir(parents=True, exist_ok=True)
ARTIFACTS.mkdir(parents=True, exist_ok=True)

K = 10
RELEVANCE_THRESHOLD = 4.0
BAYESIAN_PRIOR = 50

def section(message):
    print("\n" + "=" * 70)
    print(message)
    print("=" * 70)

def load_data():
    train = pd.read_csv(DATA / "train.csv")
    validation = pd.read_csv(DATA / "validation.csv")
    movies = pd.read_csv(DATA / "movies.csv")
    movie_genres = pd.read_csv(FEATURES / "movie_genres.csv")

    required = {"user_id", "movie_id", "rating"}
    for name, frame in [
        ("train", train),
        ("validation", validation),
    ]:
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(
                "{} is missing columns: {}".format(name, missing)
            )

    return train, validation, movies, movie_genres

def prepare_catalogue(movies, train):
    catalogue = movies[["movie_id"]].drop_duplicates().copy()
    catalogue["movie_id"] = catalogue["movie_id"].astype(int)

    stats = train.groupby("movie_id")["rating"].agg(
        rating_count="count",
        average_rating="mean"
    ).reset_index()

    global_mean = float(train["rating"].mean())

    catalogue = catalogue.merge(
        stats, on="movie_id", how="left"
    )

    catalogue["rating_count"] = (
        catalogue["rating_count"].fillna(0)
    )
    catalogue["average_rating"] = (
        catalogue["average_rating"].fillna(global_mean)
    )

    catalogue["weighted_rating"] = (
        (
            catalogue["rating_count"]
            / (catalogue["rating_count"] + BAYESIAN_PRIOR)
        ) * catalogue["average_rating"]
        +
        (
            BAYESIAN_PRIOR
            / (catalogue["rating_count"] + BAYESIAN_PRIOR)
        ) * global_mean
    )

    return catalogue, global_mean

def build_similarity(train, user_ids, movie_ids):
    positive = train[train["rating"] >= RELEVANCE_THRESHOLD]

    user_map = {v: i for i, v in enumerate(user_ids)}
    movie_map = {v: i for i, v in enumerate(movie_ids)}

    rows = positive["user_id"].map(user_map).to_numpy()
    cols = positive["movie_id"].map(movie_map).to_numpy()

    values = np.ones(len(positive), dtype=np.float32)

    user_movie = csr_matrix(
        (values, (rows, cols)),
        shape=(len(user_ids), len(movie_ids)),
        dtype=np.float32
    )

    item_user = user_movie.T.tocsr()

    similarity = cosine_similarity(
        item_user,
        dense_output=True
    ).astype(np.float32)

    np.fill_diagonal(similarity, 0.0)

    return user_movie, similarity, user_map, movie_map

def get_genre_map(movie_genres):
    columns = set(movie_genres.columns)

    if not {"movie_id", "genre"}.issubset(columns):
        raise ValueError(
            "movie_genres.csv must contain movie_id and genre columns. "
            "Found: {}".format(list(movie_genres.columns))
        )

    result = {}

    for row in movie_genres.itertuples(index=False):
        result.setdefault(int(row.movie_id), set()).add(
            str(row.genre)
        )

    return result

def calculate_diversity(recommendations, genre_map):
    values = []

    for recs in recommendations.values():
        if len(recs) < 2:
            continue

        distances = []

        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                a = genre_map.get(recs[i], set())
                b = genre_map.get(recs[j], set())

                union = a | b
                if not union:
                    continue

                similarity = len(a & b) / len(union)
                distances.append(1.0 - similarity)

        if distances:
            values.append(float(np.mean(distances)))

    return float(np.mean(values)) if values else 0.0

def evaluate(recommendations, validation, movie_ids,
             popularity_counts, genre_map):

    relevant = (
        validation[validation["rating"] >= RELEVANCE_THRESHOLD]
        .groupby("user_id")["movie_id"]
        .apply(set)
        .to_dict()
    )

    evaluable_users = sorted(relevant.keys())

    precision_values = []
    recall_values = []
    ndcg_values = []
    map_values = []
    hit_values = []

    for user_id in evaluable_users:
        actual = relevant[user_id]
        predicted = recommendations.get(user_id, [])[:K]

        hits = [1 if movie in actual else 0 for movie in predicted]

        precision_values.append(sum(hits) / K)
        recall_values.append(
            sum(hits) / len(actual) if actual else 0.0
        )
        hit_values.append(1.0 if sum(hits) > 0 else 0.0)

        dcg = sum(
            hit / np.log2(position + 2)
            for position, hit in enumerate(hits)
        )

        ideal_count = min(len(actual), K)
        idcg = sum(
            1.0 / np.log2(position + 2)
            for position in range(ideal_count)
        )

        ndcg_values.append(
            dcg / idcg if idcg > 0 else 0.0
        )

        cumulative_hits = 0
        average_precision = 0.0

        for position, hit in enumerate(hits, start=1):
            if hit:
                cumulative_hits += 1
                average_precision += cumulative_hits / position

        denominator = min(len(actual), K)
        map_values.append(
            average_precision / denominator
            if denominator else 0.0
        )

    recommended_movies = set()
    total_recommendations = 0
    novelty_values = []

    total_train_interactions = sum(popularity_counts.values())

    for recs in recommendations.values():
        for movie in recs[:K]:
            recommended_movies.add(movie)
            total_recommendations += 1

            count = popularity_counts.get(movie, 0)
            probability = (
                count / total_train_interactions
                if total_train_interactions else 0
            )

            if probability > 0:
                novelty_values.append(-np.log2(probability))

    metrics = {
        "evaluated_users": len(evaluable_users),
        "precision_at_10": float(np.mean(precision_values)),
        "recall_at_10": float(np.mean(recall_values)),
        "ndcg_at_10": float(np.mean(ndcg_values)),
        "map_at_10": float(np.mean(map_values)),
        "hit_rate_at_10": float(np.mean(hit_values)),
        "catalogue_coverage": (
            len(recommended_movies) / len(movie_ids)
        ),
        "unique_recommended_movies": len(recommended_movies),
        "total_catalogue_movies": len(movie_ids),
        "intra_list_diversity": calculate_diversity(
            recommendations, genre_map
        ),
        "average_novelty_bits": (
            float(np.mean(novelty_values))
            if novelty_values else 0.0
        ),
        "total_recommendations": total_recommendations,
    }

    return metrics

def recommend_all(
    model_name,
    train,
    validation,
    catalogue,
    movie_ids,
    user_ids,
    similarity,
    movie_map,
    genre_map
):
    seen = (
        train.groupby("user_id")["movie_id"]
        .apply(set)
        .to_dict()
    )

    positive_history = (
        train[train["rating"] >= RELEVANCE_THRESHOLD]
        .groupby("user_id")["movie_id"]
        .apply(list)
        .to_dict()
    )

    popularity = catalogue.sort_values(
        ["rating_count", "weighted_rating", "movie_id"],
        ascending=[False, False, True]
    )

    quality = catalogue.sort_values(
        ["weighted_rating", "rating_count", "movie_id"],
        ascending=[False, False, True]
    )

    popularity_order = popularity["movie_id"].astype(int).to_numpy()
    quality_order = quality["movie_id"].astype(int).to_numpy()

    popularity_scores = catalogue.set_index(
        "movie_id"
    )["rating_count"].to_dict()

    quality_scores = catalogue.set_index(
        "movie_id"
    )["weighted_rating"].to_dict()

    results = {}
    started = time.time()

    for index, user_id in enumerate(user_ids):
        rated = seen.get(user_id, set())

        if model_name == "popularity":
            order = popularity_order

        elif model_name == "quality":
            order = quality_order

        elif model_name == "item_item_cf":
            history = positive_history.get(user_id, [])

            if history:
                history_indices = [
                    movie_map[movie]
                    for movie in history
                    if movie in movie_map
                ]

                if history_indices:
                    scores = similarity[history_indices].sum(axis=0)
                else:
                    scores = np.zeros(len(movie_ids))
            else:
                scores = np.zeros(len(movie_ids))

            # Popularity provides deterministic tie-breaking.
            scores = np.asarray(scores).reshape(-1)

            popularity_tiebreak = np.array([
                popularity_scores.get(movie, 0)
                for movie in movie_ids
            ], dtype=np.float32)

            order_indices = np.lexsort((
                movie_ids,
                -popularity_tiebreak,
                -scores
            ))

            order = movie_ids[order_indices]

        else:
            raise ValueError("Unknown model: " + model_name)

        selected = []

        for movie in order:
            movie = int(movie)

            if movie in rated:
                continue

            selected.append(movie)

            if len(selected) == K:
                break

        results[int(user_id)] = selected

        if (index + 1) % 1000 == 0:
            print(
                "  {}: processed {}/{} users".format(
                    model_name, index + 1, len(user_ids)
                )
            )

    print(
        "  {} completed in {:.1f} seconds".format(
            model_name, time.time() - started
        )
    )

    return results

def save_recommendations(model_name, recommendations, movie_lookup):
    rows = []

    for user_id, movies in recommendations.items():
        for rank, movie_id in enumerate(movies, start=1):
            rows.append({
                "user_id": user_id,
                "rank": rank,
                "movie_id": movie_id,
                "title": movie_lookup.get(movie_id, "Unknown")
            })

    pd.DataFrame(rows).to_csv(
        REPORTS / "{}_recommendations.csv".format(model_name),
        index=False
    )

def main():
    section("STREAMSENSE 2.0 | RECOMMENDATION BASELINES")

    print("[1/7] Loading canonical datasets")
    train, validation, movies, movie_genres = load_data()

    train["user_id"] = train["user_id"].astype(int)
    train["movie_id"] = train["movie_id"].astype(int)
    validation["user_id"] = validation["user_id"].astype(int)
    validation["movie_id"] = validation["movie_id"].astype(int)

    movies["movie_id"] = movies["movie_id"].astype(int)

    movie_ids = np.sort(movies["movie_id"].unique())
    user_ids = np.sort(train["user_id"].unique())

    print("Training interactions:", len(train))
    print("Validation interactions:", len(validation))
    print("Users:", len(user_ids))
    print("Catalogue:", len(movie_ids))

    print("[2/7] Building training-only movie statistics")
    catalogue, global_mean = prepare_catalogue(movies, train)

    print("Training global mean:", round(global_mean, 4))

    print("[3/7] Building positive-interaction matrix")
    user_movie, similarity, user_map, movie_map = build_similarity(
        train, user_ids, movie_ids
    )

    print("Sparse matrix:", user_movie.shape)
    print("Positive interactions:", user_movie.nnz)
    print("Similarity matrix:", similarity.shape)

    print("[4/7] Building genre and catalogue metadata")
    genre_map = get_genre_map(movie_genres)

    movie_lookup = dict(zip(
        movies["movie_id"],
        movies["title"]
    ))

    popularity_counts = dict(zip(
        catalogue["movie_id"].astype(int),
        catalogue["rating_count"].astype(int)
    ))

    print("[5/7] Generating and evaluating recommendation models")

    model_metrics = {}
    model_recommendations = {}

    for model_name in [
        "popularity",
        "quality",
        "item_item_cf"
    ]:
        recommendations = recommend_all(
            model_name,
            train,
            validation,
            catalogue,
            movie_ids,
            user_ids,
            similarity,
            movie_map,
            genre_map
        )

        metrics = evaluate(
            recommendations,
            validation,
            movie_ids,
            popularity_counts,
            genre_map
        )

        model_metrics[model_name] = metrics
        model_recommendations[model_name] = recommendations

        save_recommendations(
            model_name, recommendations, movie_lookup
        )

        print("\n{} metrics:".format(model_name.upper()))
        for key, value in metrics.items():
            if isinstance(value, float):
                print("  {:28s} {:.6f}".format(key, value))
            else:
                print("  {:28s} {}".format(key, value))

    print("[6/7] Saving benchmark reports")

    metrics_frame = pd.DataFrame.from_dict(
        model_metrics, orient="index"
    )
    metrics_frame.index.name = "model"

    metrics_frame.to_csv(
        REPORTS / "baseline_model_comparison.csv"
    )

    summary = {
        "project": "StreamSense 2.0",
        "experiment": "Initial Recommendation Baselines",
        "relevance_threshold": RELEVANCE_THRESHOLD,
        "ranking_cutoff": K,
        "bayesian_prior": BAYESIAN_PRIOR,
        "training_interactions": len(train),
        "validation_interactions": len(validation),
        "training_global_mean": global_mean,
        "models": model_metrics,
        "methodology": {
            "popularity": "Training interaction count",
            "quality": "Bayesian weighted rating",
            "item_item_cf": (
                "Cosine similarity over binary positive-rating "
                "user-item interactions"
            ),
            "relevance": "Validation rating >= 4",
            "seen_items": "Training-rated movies excluded",
            "test_set_used": False
        }
    }

    with open(
        REPORTS / "baseline_experiment.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=2)

    # Save similarity matrix for later hybrid recommendation work.
    np.save(
        ARTIFACTS / "item_similarity.npy",
        similarity
    )

    print("[7/7] Benchmark completed")

    print("\n" + "=" * 70)
    print("STREAMSENSE 2.0 | BASELINE BENCHMARK COMPLETED")
    print("=" * 70)

    print(metrics_frame.round(5).to_string())
    print("\nReports:", REPORTS)
    print("Model artifacts:", ARTIFACTS)
    print("\nTest set used: NO")
    print("All evaluation metrics calculated from actual predictions.")

if __name__ == "__main__":
    main()
