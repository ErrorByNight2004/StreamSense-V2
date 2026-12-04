from pathlib import Path
import json
import re
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(r"D:\StreamSense\StreamSense-V2")
DATA = ROOT / "data" / "processed" / "v2"
FEATURES = ROOT / "data" / "features" / "v1"
REPORTS = ROOT / "reports" / "eda"
CHARTS = REPORTS / "charts"

for folder in [FEATURES, REPORTS, CHARTS]:
    folder.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("STREAMSENSE 2.0 | FEATURE ENGINEERING + EDA")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD CANONICAL DATA
# ------------------------------------------------------------

movies = pd.read_csv(DATA / "movies.csv")
users = pd.read_csv(
    DATA / "users.csv",
    dtype={"zip_code": "string"}
)
interactions = pd.read_csv(
    DATA / "interactions.csv",
    parse_dates=["timestamp_utc"]
)
train = pd.read_csv(
    DATA / "train.csv",
    parse_dates=["timestamp_utc"]
)

print("\n[1/8] Canonical data loaded")
print("Movies:", len(movies))
print("Users:", len(users))
print("All interactions:", len(interactions))
print("Training interactions:", len(train))

# ------------------------------------------------------------
# 2. MOVIE AND GENRE DIMENSIONS
# ------------------------------------------------------------

movies["release_year"] = pd.to_numeric(
    movies["title"].str.extract(r"\((\d{4})\)\s*$")[0],
    errors="coerce"
).astype("Int64")

movies["title_clean"] = movies["title"].str.replace(
    r"\s*\(\d{4}\)\s*$", "", regex=True
).str.strip()

movie_genres = (
    movies[["movie_id", "genres"]]
    .assign(genre=lambda x: x["genres"].fillna("").str.split("|"))
    .explode("genre")
)

movie_genres["genre"] = movie_genres["genre"].str.strip()

movie_genres = movie_genres[
    movie_genres["genre"].ne("")
    & movie_genres["genre"].ne("(no genres listed)")
].copy()

movie_genres = movie_genres.drop_duplicates(
    ["movie_id", "genre"]
)

movie_genres.to_csv(
    FEATURES / "movie_genres.csv", index=False
)

print("[2/8] Movie dimensions and genre bridge created")

# ------------------------------------------------------------
# 3. USER FEATURES - TRAINING DATA ONLY
# ------------------------------------------------------------

age_map = {
    1: "Under 18",
    18: "18-24",
    25: "25-34",
    35: "35-44",
    45: "45-49",
    50: "50-55",
    56: "56+"
}

occupation_map = {
    0: "Other / Not specified",
    1: "Academic / Educator",
    2: "Artist",
    3: "Clerical / Administrative",
    4: "College / Graduate Student",
    5: "Customer Service",
    6: "Doctor / Healthcare",
    7: "Executive / Managerial",
    8: "Farmer",
    9: "Homemaker",
    10: "K-12 Student",
    11: "Lawyer",
    12: "Programmer",
    13: "Retired",
    14: "Sales / Marketing",
    15: "Scientist",
    16: "Self-employed",
    17: "Technician / Engineer",
    18: "Tradesman / Craftsman",
    19: "Unemployed",
    20: "Writer"
}

users["age_group"] = users["age"].map(age_map).fillna("Unknown")
users["occupation_label"] = (
    users["occupation"].map(occupation_map).fillna("Unknown")
)
users["gender"] = users["gender"].astype(str).str.upper()

user_agg = train.groupby("user_id").agg(
    rating_count=("rating", "size"),
    average_rating=("rating", "mean"),
    rating_std=("rating", "std"),
    minimum_rating=("rating", "min"),
    maximum_rating=("rating", "max"),
    first_rating_time=("timestamp_utc", "min"),
    last_rating_time=("timestamp_utc", "max"),
    distinct_movies=("movie_id", "nunique")
).reset_index()

user_agg["rating_std"] = user_agg["rating_std"].fillna(0)

user_agg["positive_rating_rate"] = (
    train.assign(is_positive=train["rating"].ge(4))
    .groupby("user_id")["is_positive"].mean()
    .values
)

user_agg["active_span_days"] = (
    user_agg["last_rating_time"] -
    user_agg["first_rating_time"]
).dt.total_seconds() / 86400

user_agg["active_span_days"] = user_agg["active_span_days"].fillna(0)

user_agg["ratings_per_active_day"] = (
    user_agg["rating_count"] /
    user_agg["active_span_days"].clip(lower=1)
)

user_features = users.merge(
    user_agg, on="user_id", how="left"
)

user_features["rating_count"] = (
    user_features["rating_count"].fillna(0).astype(int)
)

user_features["distinct_movies"] = (
    user_features["distinct_movies"].fillna(0).astype(int)
)

user_features["activity_segment"] = pd.cut(
    user_features["rating_count"],
    bins=[-1, 20, 100, 300, float("inf")],
    labels=[
        "Low activity",
        "Moderate activity",
        "High activity",
        "Power user"
    ]
).astype(str)

user_features.to_csv(
    FEATURES / "user_features.csv", index=False
)

print("[3/8] User behavioural and demographic features created")

# ------------------------------------------------------------
# 4. MOVIE FEATURES - TRAINING DATA ONLY
# ------------------------------------------------------------

global_mean = float(train["rating"].mean())
prior_weight = 50

movie_agg = train.groupby("movie_id").agg(
    rating_count=("rating", "size"),
    average_rating=("rating", "mean"),
    rating_std=("rating", "std"),
    unique_raters=("user_id", "nunique")
).reset_index()

movie_agg["rating_std"] = movie_agg["rating_std"].fillna(0)

movie_agg["weighted_rating"] = (
    (movie_agg["rating_count"] /
     (movie_agg["rating_count"] + prior_weight))
    * movie_agg["average_rating"]
    +
    (prior_weight /
     (movie_agg["rating_count"] + prior_weight))
    * global_mean
)

movie_features = movies.merge(
    movie_agg, on="movie_id", how="left"
)

movie_features["rating_count"] = (
    movie_features["rating_count"].fillna(0).astype(int)
)

movie_features["unique_raters"] = (
    movie_features["unique_raters"].fillna(0).astype(int)
)

movie_features["weighted_rating"] = (
    movie_features["weighted_rating"].fillna(global_mean)
)

movie_features["catalogue_status"] = np.where(
    movie_features["rating_count"] > 0,
    "Observed in training",
    "Unobserved in training"
)

movie_features["popularity_rank"] = (
    movie_features["rating_count"]
    .rank(method="min", ascending=False)
    .astype(int)
)

movie_genre_counts = (
    movie_genres.groupby("movie_id")
    .agg(genre_count=("genre", "nunique"))
    .reset_index()
)

movie_features = movie_features.merge(
    movie_genre_counts, on="movie_id", how="left"
)

movie_features["genre_count"] = (
    movie_features["genre_count"].fillna(0).astype(int)
)

movie_features.to_csv(
    FEATURES / "movie_features.csv", index=False
)

print("[4/8] Movie quality, popularity and catalogue features created")

# ------------------------------------------------------------
# 5. USER-GENRE PREFERENCES - TRAINING DATA ONLY
# ------------------------------------------------------------

train_genres = train[
    ["user_id", "movie_id", "rating"]
].merge(
    movie_genres[["movie_id", "genre"]],
    on="movie_id",
    how="inner"
)

user_genre_preferences = train_genres.groupby(
    ["user_id", "genre"]
).agg(
    genre_rating_count=("rating", "size"),
    average_genre_rating=("rating", "mean"),
    positive_rating_rate=("rating", lambda x: (x >= 4).mean())
).reset_index()

user_genre_preferences["preference_lift"] = (
    user_genre_preferences["average_genre_rating"]
    - global_mean
)

user_genre_preferences.to_csv(
    FEATURES / "user_genre_preferences.csv",
    index=False
)

# ------------------------------------------------------------
# 6. GENRE INTELLIGENCE
# ------------------------------------------------------------

genre_catalogue = movie_genres.groupby("genre").agg(
    catalogue_movies=("movie_id", "nunique")
).reset_index()

genre_interactions = train_genres.groupby("genre").agg(
    training_ratings=("rating", "size"),
    unique_raters=("user_id", "nunique"),
    average_rating=("rating", "mean"),
    positive_rating_rate=("rating", lambda x: (x >= 4).mean())
).reset_index()

genre_features = genre_catalogue.merge(
    genre_interactions, on="genre", how="left"
)

genre_features["training_ratings"] = (
    genre_features["training_ratings"].fillna(0).astype(int)
)

genre_features["unique_raters"] = (
    genre_features["unique_raters"].fillna(0).astype(int)
)

genre_features["demand_per_catalogue_movie"] = (
    genre_features["training_ratings"] /
    genre_features["catalogue_movies"].clip(lower=1)
)

genre_features.to_csv(
    FEATURES / "genre_features.csv", index=False
)

print("[5/8] Genre demand and preference features created")

# ------------------------------------------------------------
# 7. HISTORICAL PRODUCT / BUSINESS ANALYTICS
# ------------------------------------------------------------

# These are descriptive historical metrics, not model features.
historical = interactions.copy()

historical["year_month"] = (
    historical["timestamp_utc"].dt.to_period("M").astype(str)
)

monthly_activity = historical.groupby("year_month").agg(
    rating_events=("rating", "size"),
    active_users=("user_id", "nunique"),
    movies_rated=("movie_id", "nunique"),
    average_rating=("rating", "mean")
).reset_index()

monthly_activity.to_csv(
    REPORTS / "monthly_activity.csv", index=False
)

rating_distribution = (
    historical["rating"]
    .value_counts()
    .sort_index()
    .rename_axis("rating")
    .reset_index(name="count")
)

rating_distribution.to_csv(
    REPORTS / "rating_distribution.csv", index=False
)

# Historical genre engagement
historical_genres = historical[
    ["user_id", "movie_id", "rating"]
].merge(
    movie_genres[["movie_id", "genre"]],
    on="movie_id",
    how="inner"
)

historical_genre_performance = historical_genres.groupby(
    "genre"
).agg(
    rating_events=("rating", "size"),
    unique_users=("user_id", "nunique"),
    average_rating=("rating", "mean"),
    positive_rating_rate=("rating", lambda x: (x >= 4).mean())
).reset_index()

historical_genre_performance = historical_genre_performance.merge(
    genre_catalogue, on="genre", how="left"
)

historical_genre_performance["events_per_catalogue_movie"] = (
    historical_genre_performance["rating_events"] /
    historical_genre_performance["catalogue_movies"].clip(lower=1)
)

historical_genre_performance.to_csv(
    REPORTS / "historical_genre_performance.csv",
    index=False
)

# User segments - descriptive historical activity
historical_user_activity = historical.groupby("user_id").agg(
    total_ratings=("rating", "size"),
    distinct_movies=("movie_id", "nunique"),
    average_rating=("rating", "mean"),
    positive_rating_rate=("rating", lambda x: (x >= 4).mean())
).reset_index()

historical_user_activity["activity_segment"] = pd.cut(
    historical_user_activity["total_ratings"],
    bins=[-1, 20, 100, 300, float("inf")],
    labels=[
        "Low activity",
        "Moderate activity",
        "High activity",
        "Power user"
    ]
).astype(str)

historical_user_activity.to_csv(
    REPORTS / "historical_user_segments.csv",
    index=False
)

print("[6/8] Historical product and business analytics created")

# ------------------------------------------------------------
# 8. VISUAL ANALYTICS
# ------------------------------------------------------------

plt.figure(figsize=(9, 5))
plt.bar(
    rating_distribution["rating"].astype(str),
    rating_distribution["count"]
)
plt.title("Historical Rating Distribution")
plt.xlabel("Rating")
plt.ylabel("Number of Ratings")
plt.tight_layout()
plt.savefig(CHARTS / "rating_distribution.png", dpi=150)
plt.close()

monthly_plot = monthly_activity.copy()
monthly_plot["year_month"] = pd.to_datetime(
    monthly_plot["year_month"] + "-01"
)

plt.figure(figsize=(12, 5))
plt.plot(
    monthly_plot["year_month"],
    monthly_plot["rating_events"]
)
plt.title("Historical Monthly Rating Activity")
plt.xlabel("Month")
plt.ylabel("Rating Events")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(CHARTS / "monthly_activity.png", dpi=150)
plt.close()

top_genres = genre_features.sort_values(
    "training_ratings", ascending=False
).head(12).sort_values("training_ratings")

plt.figure(figsize=(10, 6))
plt.barh(
    top_genres["genre"],
    top_genres["training_ratings"]
)
plt.title("Most Engaged Genres - Training Data")
plt.xlabel("Rating Events")
plt.tight_layout()
plt.savefig(CHARTS / "genre_demand.png", dpi=150)
plt.close()

plt.figure(figsize=(10, 6))
top_movies = movie_features.sort_values(
    "rating_count", ascending=False
).head(15).sort_values("rating_count")

plt.barh(
    top_movies["title_clean"],
    top_movies["rating_count"]
)
plt.title("Most Rated Movies - Training Data")
plt.xlabel("Number of Ratings")
plt.tight_layout()
plt.savefig(CHARTS / "top_movies.png", dpi=150)
plt.close()

print("[7/8] EDA visualisations exported")

# ------------------------------------------------------------
# REPORT
# ------------------------------------------------------------

segment_counts = (
    historical_user_activity["activity_segment"]
    .value_counts()
    .to_dict()
)

summary = {
    "project": "StreamSense 2.0",
    "feature_version": "v1",
    "model_feature_source": "training split only",
    "historical_analytics_source": "complete canonical interactions",
    "global_training_rating_mean": global_mean,
    "users": int(len(user_features)),
    "movies": int(len(movie_features)),
    "genres": int(len(genre_features)),
    "user_genre_preference_rows": int(len(user_genre_preferences)),
    "movies_without_training_ratings": int(
        (movie_features["rating_count"] == 0).sum()
    ),
    "historical_activity_segments": {
        str(k): int(v) for k, v in segment_counts.items()
    },
    "feature_files": [
        "user_features.csv",
        "movie_features.csv",
        "movie_genres.csv",
        "user_genre_preferences.csv",
        "genre_features.csv"
    ],
    "chart_files": [
        "rating_distribution.png",
        "monthly_activity.png",
        "genre_demand.png",
        "top_movies.png"
    ]
}

with open(REPORTS / "eda_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

markdown = """# StreamSense 2.0 - EDA and Feature Engineering

## Data boundaries

- Model features are calculated using the training split only.
- Historical product analytics use the complete interaction history.
- Historical rating events are not equivalent to product impressions, clicks,
  watch starts, or completed views.
- Activity segments are descriptive categories, not observed retention labels.

## Dataset overview

- Users: {users:,}
- Catalogue movies: {movies:,}
- Genres: {genres:,}
- Training global mean rating: {mean:.4f}
- Movies without training ratings: {cold:,}

## User activity segments

{segments}

## Generated feature tables

{feature_files}

## Generated charts

{chart_files}

## Interpretation cautions

- Ratings measure explicit feedback, not passive consumption.
- Rating count is a proxy for historical activity, not session engagement.
- Genre demand is affected by catalogue size and historical exposure.
- Weighted movie rating uses a prior weight of {prior}.
- No revenue, CTR, retention, or watch-time outcomes are inferred from ratings.
""".format(
    users=len(user_features),
    movies=len(movie_features),
    genres=len(genre_features),
    mean=global_mean,
    cold=int((movie_features["rating_count"] == 0).sum()),
    segments="\n".join(
        "- {}: {:,}".format(k, v)
        for k, v in segment_counts.items()
    ),
    feature_files="\n".join(
        "- `{}`".format(x) for x in summary["feature_files"]
    ),
    chart_files="\n".join(
        "- `{}`".format(x) for x in summary["chart_files"]
    ),
    prior=prior_weight
)

with open(REPORTS / "EDA_AND_FEATURES_REPORT.md", "w", encoding="utf-8") as f:
    f.write(markdown)

print("[8/8] EDA summary and report saved")

print("\n" + "=" * 70)
print("FEATURE ENGINEERING + EDA COMPLETED")
print("=" * 70)
print("Feature output:", FEATURES)
print("EDA output:", REPORTS)
print("Charts:", CHARTS)
print("\nTraining global mean rating: {:.4f}".format(global_mean))
print("Users:", len(user_features))
print("Movies:", len(movie_features))
print("Genres:", len(genre_features))
print("User-genre preference rows:", len(user_genre_preferences))
print("Cold-start movies:", summary["movies_without_training_ratings"])
print("\nAll outputs generated.")
