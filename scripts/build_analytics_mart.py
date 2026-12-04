from pathlib import Path
import sqlite3
import pandas as pd
import json

ROOT = Path(r"D:\StreamSense\StreamSense-V2")
DATA = ROOT / "data" / "processed" / "v2"
FEATURES = ROOT / "data" / "features" / "v1"
ANALYTICS = ROOT / "data" / "analytics"
REPORTS = ROOT / "reports" / "business"
SQL_DIR = ROOT / "sql" / "analytics"

for folder in [ANALYTICS, REPORTS, SQL_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

DB = ANALYTICS / "streamsense_analytics.db"

print("=" * 70)
print("STREAMSENSE 2.0 | ANALYTICS DATA MART")
print("=" * 70)

# --------------------------------------------------
# 1. LOAD FEATURE AND CANONICAL DATASETS
# --------------------------------------------------

users = pd.read_csv(FEATURES / "user_features.csv")
movies = pd.read_csv(FEATURES / "movie_features.csv")
movie_genres = pd.read_csv(FEATURES / "movie_genres.csv")
user_genres = pd.read_csv(FEATURES / "user_genre_preferences.csv")
genre_features = pd.read_csv(FEATURES / "genre_features.csv")
interactions = pd.read_csv(DATA / "interactions.csv")

print("\n[1/7] Analytical datasets loaded")

# --------------------------------------------------
# 2. CREATE DATABASE
# --------------------------------------------------

if DB.exists():
    DB.unlink()

conn = sqlite3.connect(str(DB))

# --------------------------------------------------
# 3. LOAD DIMENSIONS AND FACT TABLES
# --------------------------------------------------

users.to_sql(
    "dim_user", conn, index=False,
    if_exists="replace", chunksize=1000
)

movies.to_sql(
    "dim_movie", conn, index=False,
    if_exists="replace", chunksize=1000
)

genres = pd.DataFrame({
    "genre": sorted(movie_genres["genre"].dropna().unique())
})

genres.to_sql(
    "dim_genre", conn, index=False,
    if_exists="replace"
)

movie_genres.to_sql(
    "bridge_movie_genre", conn, index=False,
    if_exists="replace", chunksize=1000
)

user_genres.to_sql(
    "user_genre_preferences", conn, index=False,
    if_exists="replace", chunksize=1000
)

genre_features.to_sql(
    "genre_features", conn, index=False,
    if_exists="replace"
)

fact = interactions[
    ["user_id", "movie_id", "rating",
     "timestamp_unix", "timestamp_utc"]
].copy()

fact.to_sql(
    "fact_rating", conn, index=False,
    if_exists="replace", chunksize=25000
)

print("[2/7] Dimensions, bridge and fact tables loaded")

# --------------------------------------------------
# 4. INDEXES
# --------------------------------------------------

indexes = [
    "CREATE INDEX idx_fact_user ON fact_rating(user_id)",
    "CREATE INDEX idx_fact_movie ON fact_rating(movie_id)",
    "CREATE INDEX idx_fact_time ON fact_rating(timestamp_utc)",
    "CREATE INDEX idx_bridge_movie ON bridge_movie_genre(movie_id)",
    "CREATE INDEX idx_bridge_genre ON bridge_movie_genre(genre)",
    "CREATE INDEX idx_user_genre_user ON user_genre_preferences(user_id)",
    "CREATE INDEX idx_movie_rank ON dim_movie(popularity_rank)"
]

for statement in indexes:
    conn.execute(statement)

conn.commit()

print("[3/7] Analytical indexes created")

# --------------------------------------------------
# 5. ANALYTICAL VIEWS
# --------------------------------------------------

views = {}

views["monthly_rating_activity"] = """
SELECT
    substr(timestamp_utc, 1, 7) AS year_month,
    COUNT(*) AS rating_events,
    COUNT(DISTINCT user_id) AS active_users,
    COUNT(DISTINCT movie_id) AS movies_rated,
    ROUND(AVG(rating), 4) AS average_rating
FROM fact_rating
GROUP BY substr(timestamp_utc, 1, 7)
"""

views["user_activity_segments"] = """
SELECT
    activity_segment,
    COUNT(*) AS users,
    ROUND(AVG(rating_count), 2) AS average_ratings,
    ROUND(AVG(average_rating), 3) AS average_user_rating,
    ROUND(AVG(positive_rating_rate), 4) AS average_positive_rate
FROM dim_user
GROUP BY activity_segment
"""

views["genre_performance"] = """
SELECT
    g.genre,
    g.catalogue_movies,
    g.training_ratings,
    g.unique_raters,
    ROUND(g.average_rating, 3) AS average_rating,
    ROUND(g.positive_rating_rate, 4) AS positive_rating_rate,
    ROUND(g.demand_per_catalogue_movie, 2) AS demand_per_movie
FROM genre_features g
ORDER BY g.training_ratings DESC
"""

views["catalogue_opportunities"] = """
SELECT
    movie_id,
    title,
    genres,
    release_year,
    rating_count,
    ROUND(average_rating, 3) AS average_rating,
    ROUND(weighted_rating, 3) AS weighted_rating,
    popularity_rank,
    catalogue_status
FROM dim_movie
ORDER BY
    CASE WHEN rating_count = 0 THEN 0 ELSE 1 END,
    rating_count ASC
"""

views["movie_quality_leaders"] = """
SELECT
    movie_id,
    title,
    genres,
    rating_count,
    ROUND(average_rating, 3) AS average_rating,
    ROUND(weighted_rating, 3) AS weighted_rating
FROM dim_movie
WHERE rating_count >= 50
ORDER BY weighted_rating DESC
"""

views["user_preference_summary"] = """
SELECT
    p.genre,
    COUNT(DISTINCT p.user_id) AS interested_users,
    ROUND(AVG(p.average_genre_rating), 3) AS average_genre_rating,
    ROUND(AVG(p.positive_rating_rate), 4) AS positive_rate,
    ROUND(AVG(p.preference_lift), 4) AS average_preference_lift
FROM user_genre_preferences p
GROUP BY p.genre
ORDER BY interested_users DESC
"""

for name, query in views.items():
    conn.execute(
        "CREATE VIEW {} AS {}".format(name, query)
    )

conn.commit()

print("[4/7] Six analytical SQL views created")

# --------------------------------------------------
# 6. EXPORT ANALYTICAL REPORTS
# --------------------------------------------------

report_names = [
    "monthly_rating_activity",
    "user_activity_segments",
    "genre_performance",
    "catalogue_opportunities",
    "movie_quality_leaders",
    "user_preference_summary"
]

for name in report_names:
    df = pd.read_sql_query(
        "SELECT * FROM {}".format(name), conn
    )

    df.to_csv(
        REPORTS / "{}.csv".format(name),
        index=False
    )

print("[5/7] Business analytics reports exported")

# --------------------------------------------------
# 7. DATA MART QUALITY REPORT
# --------------------------------------------------

table_names = [
    "dim_user",
    "dim_movie",
    "dim_genre",
    "bridge_movie_genre",
    "user_genre_preferences",
    "genre_features",
    "fact_rating"
]

table_counts = {}

for table in table_names:
    count = conn.execute(
        "SELECT COUNT(*) FROM {}".format(table)
    ).fetchone()[0]

    table_counts[table] = int(count)

foreign_key_checks = {
    "ratings_unknown_users": conn.execute("""
        SELECT COUNT(*)
        FROM fact_rating f
        LEFT JOIN dim_user u ON f.user_id = u.user_id
        WHERE u.user_id IS NULL
    """).fetchone()[0],

    "ratings_unknown_movies": conn.execute("""
        SELECT COUNT(*)
        FROM fact_rating f
        LEFT JOIN dim_movie m ON f.movie_id = m.movie_id
        WHERE m.movie_id IS NULL
    """).fetchone()[0],

    "genre_links_unknown_movies": conn.execute("""
        SELECT COUNT(*)
        FROM bridge_movie_genre b
        LEFT JOIN dim_movie m ON b.movie_id = m.movie_id
        WHERE m.movie_id IS NULL
    """).fetchone()[0]
}

assert all(value == 0 for value in foreign_key_checks.values()), \
    "Data mart referential integrity failed"

quality = {
    "project": "StreamSense 2.0",
    "database": str(DB),
    "engine": "SQLite",
    "tables": table_counts,
    "views": list(views.keys()),
    "referential_integrity": {
        key: int(value)
        for key, value in foreign_key_checks.items()
    },
    "status": "passed"
}

with open(REPORTS / "data_mart_quality.json", "w") as f:
    json.dump(quality, f, indent=4)

# Export reusable SQL definitions
sql_text = []

for name, query in views.items():
    sql_text.append(
        "-- VIEW: {}\nCREATE VIEW {} AS\n{};\n".format(
            name, name, query.strip()
        )
    )

with open(SQL_DIR / "analytics_views.sql", "w", encoding="utf-8") as f:
    f.write("\n\n".join(sql_text))

# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("[6/7] Data mart integrity checks passed")
print("[7/7] SQL definitions and quality report exported")

print("\n" + "=" * 70)
print("STREAMSENSE 2.0 | ANALYTICS DATA MART COMPLETED")
print("=" * 70)

for name, count in table_counts.items():
    print("{:<28} {:>12,}".format(name, count))

print("\nSQL views:", len(views))
print("Database:", DB)
print("Business reports:", REPORTS)
print("SQL definitions:", SQL_DIR / "analytics_views.sql")
print("\nReferential integrity:", foreign_key_checks)
print("\nAll data mart checks passed.")

conn.close()
