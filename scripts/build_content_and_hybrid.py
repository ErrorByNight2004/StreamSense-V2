import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import rankdata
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
THRESHOLD = 4.0
BAYESIAN_PRIOR = 50
GENRE_PRIOR = 20

# Hybrid rank-fusion weights.
HYBRID_WEIGHTS = {
    "collaborative": 0.55,
    "content": 0.35,
    "popularity": 0.10
}


def section(message):
    print("\n" + "=" * 70)
    print(message)
    print("=" * 70)


def load_data():
    train = pd.read_csv(DATA / "train.csv")
    validation = pd.read_csv(DATA / "validation.csv")
    movies = pd.read_csv(FEATURES / "movie_features.csv")
    movie_genres = pd.read_csv(FEATURES / "movie_genres.csv")
    user_preferences = pd.read_csv(
        FEATURES / "user_genre_preferences.csv"
    )
    genre_features = pd.read_csv(FEATURES / "genre_features.csv")

    return (
        train,
        validation,
        movies,
        movie_genres,
        user_preferences,
        genre_features
    )


def build_catalogue(movies, train):
    catalogue = movies[["movie_id", "title"]].copy()
    catalogue["movie_id"] = catalogue["movie_id"].astype(int)

    stats = train.groupby("movie_id")["rating"].agg(
        rating_count="count",
        average_rating="mean"
    ).reset_index()

    global_mean = float(train["rating"].mean())

    catalogue = catalogue.drop(
        columns=["rating_count", "average_rating"],
        errors="ignore"
    ).merge(stats, on="movie_id", how="left")

    catalogue["rating_count"] = (
        catalogue["rating_count"].fillna(0)
    )
    catalogue["average_rating"] = (
        catalogue["average_rating"].fillna(global_mean)
    )

    catalogue["weighted_rating"] = (
        catalogue["rating_count"]
        / (catalogue["rating_count"] + BAYESIAN_PRIOR)
        * catalogue["average_rating"]
        +
        BAYESIAN_PRIOR
        / (catalogue["rating_count"] + BAYESIAN_PRIOR)
        * global_mean
    )

    return catalogue, global_mean


def build_genre_matrices(
    user_ids,
    movie_ids,
    movie_genres,
    user_preferences,
    genre_features,
    global_mean
):
    genres = sorted(
        set(movie_genres["genre"].dropna().astype(str))
        | set(genre_features["genre"].dropna().astype(str))
    )

    genre_map = {g: i for i, g in enumerate(genres)}
    user_map = {int(u): i for i, u in enumerate(user_ids)}
    movie_map = {int(m): i for i, m in enumerate(movie_ids)}

    movie_matrix = np.zeros(
        (len(movie_ids), len(genres)),
        dtype=np.float32
    )

    for row in movie_genres.itertuples(index=False):
        movie = int(row.movie_id)
        genre = str(row.genre)

        if movie in movie_map and genre in genre_map:
            movie_matrix[
                movie_map[movie], genre_map[genre]
            ] = 1.0

    # Default unseen user-genre preferences to the global
    # genre average, shrunk towards the training global mean.
    genre_defaults = {}

    for row in genre_features.itertuples(index=False):
        genre = str(row.genre)
        average = float(row.average_rating)

        if not np.isfinite(average):
            average = global_mean

        genre_defaults[genre] = average

    user_matrix = np.zeros(
        (len(user_ids), len(genres)),
        dtype=np.float32
    )

    for genre, j in genre_map.items():
        user_matrix[:, j] = genre_defaults.get(
            genre, global_mean
        )

    # Personalise the genre score using training-only user
    # preferences and a Bayesian shrinkage prior.
    for row in user_preferences.itertuples(index=False):
        user = int(row.user_id)
        genre = str(row.genre)

        if user not in user_map or genre not in genre_map:
            continue

        count = float(row.genre_rating_count)
        average = float(row.average_genre_rating)

        posterior = (
            count * average + GENRE_PRIOR * global_mean
        ) / (count + GENRE_PRIOR)

        user_matrix[
            user_map[user], genre_map[genre]
        ] = posterior

    # Score a movie by the average predicted user preference
    # across its genres.
    genre_counts = movie_matrix.sum(axis=1)
    genre_counts[genre_counts == 0] = 1.0

    content_scores = (
        user_matrix @ movie_matrix.T
    ) / genre_counts.reshape(1, -1)

    return (
        content_scores,
        user_matrix,
        movie_matrix,
        genres,
        user_map,
        movie_map
    )


def build_collaborative_similarity(
    train, user_ids, movie_ids, user_map, movie_map
):
    positive = train[train["rating"] >= THRESHOLD]

    rows = positive["user_id"].map(user_map).to_numpy()
    cols = positive["movie_id"].map(movie_map).to_numpy()

    matrix = csr_matrix(
        (
            np.ones(len(positive), dtype=np.float32),
            (rows, cols)
        ),
        shape=(len(user_ids), len(movie_ids)),
        dtype=np.float32
    )

    similarity = cosine_similarity(
        matrix.T.tocsr(),
        dense_output=True
    ).astype(np.float32)

    np.fill_diagonal(similarity, 0.0)

    return matrix, similarity


def rank_normalise(scores):
    scores = np.asarray(scores, dtype=np.float64)

    if len(scores) <= 1:
        return np.ones(len(scores), dtype=np.float32)

    ranks = rankdata(-scores, method="average")

    return (
        1.0 - (ranks - 1.0) / (len(scores) - 1.0)
    ).astype(np.float32)


def build_recommendations(
    model_name,
    user_ids,
    movie_ids,
    catalogue,
    train,
    content_scores,
    similarity,
    user_map,
    movie_map
):
    seen = (
        train.groupby("user_id")["movie_id"]
        .apply(set)
        .to_dict()
    )

    positive_history = (
        train[train["rating"] >= THRESHOLD]
        .groupby("user_id")["movie_id"]
        .apply(list)
        .to_dict()
    )

    popularity = catalogue.set_index(
        "movie_id"
    )["rating_count"].to_dict()

    quality = catalogue.set_index(
        "movie_id"
    )["weighted_rating"].to_dict()

    popularity_array = np.array(
        [popularity.get(int(m), 0) for m in movie_ids],
        dtype=np.float32
    )

    quality_array = np.array(
        [quality.get(int(m), 0) for m in movie_ids],
        dtype=np.float32
    )

    results = {}
    started = time.time()

    for index, user_id in enumerate(user_ids):
        rated = seen.get(int(user_id), set())

        candidate_mask = np.array(
            [int(m) not in rated for m in movie_ids],
            dtype=bool
        )

        candidates = movie_ids[candidate_mask]

        if len(candidates) == 0:
            results[int(user_id)] = []
            continue

        candidate_indices = np.flatnonzero(candidate_mask)

        content_vector = content_scores[
            user_map[int(user_id)]
        ]

        if model_name in ("content", "hybrid"):
            content_rank = rank_normalise(
                content_vector[candidate_mask]
            )

        if model_name in ("item_item_cf", "hybrid"):
            history = positive_history.get(int(user_id), [])

            history_indices = [
                movie_map[m]
                for m in history
                if m in movie_map
            ]

            if history_indices:
                cf_vector = similarity[
                    history_indices
                ].sum(axis=0)
            else:
                cf_vector = np.zeros(
                    len(movie_ids), dtype=np.float32
                )

            cf_rank = rank_normalise(
                cf_vector[candidate_mask]
            )

        if model_name == "popularity":
            scores = popularity_array[candidate_mask]

        elif model_name == "quality":
            scores = quality_array[candidate_mask]

        elif model_name == "item_item_cf":
            scores = cf_vector[candidate_mask]

        elif model_name == "content":
            scores = content_vector[candidate_mask]

        elif model_name == "hybrid":
            popularity_rank = rank_normalise(
                popularity_array[candidate_mask]
            )

            scores = (
                HYBRID_WEIGHTS["collaborative"] * cf_rank
                +
                HYBRID_WEIGHTS["content"] * content_rank
                +
                HYBRID_WEIGHTS["popularity"] * popularity_rank
            )

        else:
            raise ValueError("Unknown model: " + model_name)

        # Stable deterministic tie-breaking by movie ID.
        order = np.lexsort((candidates, -scores))

        selected = candidates[order[:K]]

        results[int(user_id)] = [
            int(m) for m in selected
        ]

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


def build_genre_lookup(movie_genres):
    result = {}

    for row in movie_genres.itertuples(index=False):
        result.setdefault(int(row.movie_id), set()).add(
            str(row.genre)
        )

    return result


def calculate_diversity(recommendations, genre_lookup):
    values = []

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
            values.append(float(np.mean(distances)))

    return float(np.mean(values)) if values else 0.0


def evaluate(
    recommendations,
    validation,
    movie_ids,
    popularity_counts,
    genre_lookup
):
    relevant = (
        validation[validation["rating"] >= THRESHOLD]
        .groupby("user_id")["movie_id"]
        .apply(set)
        .to_dict()
    )

    users = sorted(relevant.keys())

    precisions = []
    recalls = []
    ndcgs = []
    maps = []
    hits = []

    for user_id in users:
        actual = relevant[user_id]
        predicted = recommendations.get(int(user_id), [])[:K]

        flags = [
            1 if movie in actual else 0
            for movie in predicted
        ]

        hit_count = sum(flags)

        precisions.append(hit_count / K)
        recalls.append(
            hit_count / len(actual) if actual else 0.0
        )
        hits.append(1.0 if hit_count else 0.0)

        dcg = sum(
            flag / np.log2(position + 2)
            for position, flag in enumerate(flags)
        )

        ideal = min(len(actual), K)
        idcg = sum(
            1.0 / np.log2(position + 2)
            for position in range(ideal)
        )

        ndcgs.append(dcg / idcg if idcg else 0.0)

        cumulative = 0
        ap = 0.0

        for position, flag in enumerate(flags, start=1):
            if flag:
                cumulative += 1
                ap += cumulative / position

        maps.append(
            ap / min(len(actual), K)
            if actual else 0.0
        )

    recommended = set()
    novelty = []

    total_interactions = sum(popularity_counts.values())

    for recs in recommendations.values():
        for movie in recs[:K]:
            recommended.add(movie)

            count = popularity_counts.get(movie, 0)
            probability = (
                count / total_interactions
                if total_interactions else 0
            )

            if probability > 0:
                novelty.append(-np.log2(probability))

    return {
        "evaluated_users": len(users),
        "precision_at_10": float(np.mean(precisions)),
        "recall_at_10": float(np.mean(recalls)),
        "ndcg_at_10": float(np.mean(ndcgs)),
        "map_at_10": float(np.mean(maps)),
        "hit_rate_at_10": float(np.mean(hits)),
        "catalogue_coverage": len(recommended) / len(movie_ids),
        "unique_recommended_movies": len(recommended),
        "total_catalogue_movies": len(movie_ids),
        "intra_list_diversity": calculate_diversity(
            recommendations, genre_lookup
        ),
        "average_novelty_bits": (
            float(np.mean(novelty)) if novelty else 0.0
        ),
        "total_recommendations": sum(
            len(v) for v in recommendations.values()
        )
    }


def save_recommendations(name, recommendations, titles):
    rows = []

    for user_id, recs in recommendations.items():
        for rank, movie_id in enumerate(recs, start=1):
            rows.append({
                "user_id": user_id,
                "rank": rank,
                "movie_id": movie_id,
                "title": titles.get(movie_id, "Unknown")
            })

    pd.DataFrame(rows).to_csv(
        REPORTS / "{}_recommendations.csv".format(name),
        index=False
    )


def main():
    section("STREAMSENSE 2.0 | CONTENT + HYBRID MODELS")

    print("[1/7] Loading training, validation and feature datasets")

    (
        train,
        validation,
        movies,
        movie_genres,
        user_preferences,
        genre_features
    ) = load_data()

    for frame in (train, validation):
        frame["user_id"] = frame["user_id"].astype(int)
        frame["movie_id"] = frame["movie_id"].astype(int)

    movies["movie_id"] = movies["movie_id"].astype(int)
    movie_genres["movie_id"] = movie_genres["movie_id"].astype(int)
    user_preferences["user_id"] = (
        user_preferences["user_id"].astype(int)
    )

    user_ids = np.sort(train["user_id"].unique())
    movie_ids = np.sort(movies["movie_id"].unique())

    print("Training interactions:", len(train))
    print("Validation interactions:", len(validation))
    print("Users:", len(user_ids))
    print("Movies:", len(movie_ids))

    print("[2/7] Preparing catalogue and training statistics")

    catalogue, global_mean = build_catalogue(movies, train)

    popularity_counts = dict(zip(
        catalogue["movie_id"].astype(int),
        catalogue["rating_count"].astype(int)
    ))

    titles = dict(zip(
        catalogue["movie_id"].astype(int),
        catalogue["title"]
    ))

    print("Training global mean:", round(global_mean, 4))

    print("[3/7] Building user-genre and movie-genre matrices")

    (
        content_scores,
        user_genre_matrix,
        movie_genre_matrix,
        genres,
        user_map,
        movie_map
    ) = build_genre_matrices(
        user_ids,
        movie_ids,
        movie_genres,
        user_preferences,
        genre_features,
        global_mean
    )

    print("Genre dimensions:", len(genres))
    print("User-genre matrix:", user_genre_matrix.shape)
    print("Movie-genre matrix:", movie_genre_matrix.shape)
    print("Content score matrix:", content_scores.shape)

    print("[4/7] Building collaborative filtering similarity")

    interaction_matrix, similarity = build_collaborative_similarity(
        train, user_ids, movie_ids, user_map, movie_map
    )

    print("Positive interactions:", interaction_matrix.nnz)
    print("Similarity matrix:", similarity.shape)

    print("[5/7] Generating five recommendation models")

    genre_lookup = build_genre_lookup(movie_genres)

    metrics = {}
    recommendation_sets = {}

    for name in [
        "popularity",
        "quality",
        "item_item_cf",
        "content",
        "hybrid"
    ]:
        recommendations = build_recommendations(
            name,
            user_ids,
            movie_ids,
            catalogue,
            train,
            content_scores,
            similarity,
            user_map,
            movie_map
        )

        result = evaluate(
            recommendations,
            validation,
            movie_ids,
            popularity_counts,
            genre_lookup
        )

        recommendation_sets[name] = recommendations
        metrics[name] = result

        save_recommendations(name, recommendations, titles)

        print("\n{} metrics:".format(name.upper()))

        for key, value in result.items():
            if isinstance(value, float):
                print("  {:28s} {:.6f}".format(key, value))
            else:
                print("  {:28s} {}".format(key, value))

    print("[6/7] Saving model comparison and artifacts")

    comparison = pd.DataFrame.from_dict(
        metrics, orient="index"
    )
    comparison.index.name = "model"

    comparison.to_csv(
        REPORTS / "five_model_comparison.csv"
    )

    summary = {
        "experiment": "Content-Based and Hybrid Recommendation",
        "relevance_threshold": THRESHOLD,
        "ranking_cutoff": K,
        "training_interactions": len(train),
        "validation_interactions": len(validation),
        "test_set_used": False,
        "hybrid_weights": HYBRID_WEIGHTS,
        "content_method": (
            "User genre ratings shrunk towards training global mean; "
            "movie score is average preference across its genres."
        ),
        "collaborative_method": (
            "Cosine similarity over binary positive-rating interactions."
        ),
        "hybrid_method": (
            "Weighted rank fusion of collaborative, content and popularity."
        ),
        "models": metrics
    }

    with open(
        REPORTS / "five_model_experiment.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=2)

    np.save(
        ARTIFACTS / "content_scores.npy",
        content_scores
    )
    np.save(
        ARTIFACTS / "user_genre_matrix.npy",
        user_genre_matrix
    )
    np.save(
        ARTIFACTS / "movie_genre_matrix.npy",
        movie_genre_matrix
    )
    np.save(
        ARTIFACTS / "item_similarity.npy",
        similarity
    )

    with open(
        ARTIFACTS / "genre_index.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            {
                "genres": genres,
                "user_ids": [int(x) for x in user_ids],
                "movie_ids": [int(x) for x in movie_ids]
            },
            file,
            indent=2
        )

    print("[7/7] Five-model experiment completed")

    print("\n" + "=" * 70)
    print("STREAMSENSE 2.0 | FIVE-MODEL COMPARISON")
    print("=" * 70)

    print(comparison.round(5).to_string())

    print("\nReports:", REPORTS)
    print("Artifacts:", ARTIFACTS)
    print("\nTest set used: NO")


if __name__ == "__main__":
    main()
