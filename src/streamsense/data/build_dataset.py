from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "data" / "raw"
OUTPUT = ROOT / "data" / "processed" / "v2"

OUTPUT.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("STREAMSENSE V2 | CANONICAL DATA PIPELINE")
print("=" * 65)

# --------------------------------------------------
# 1. INGESTION
# --------------------------------------------------

movies = pd.read_csv(SOURCE / "movies.csv")
ratings = pd.read_csv(SOURCE / "ratings.csv")
users = pd.read_csv(
    SOURCE / "users.csv",
    dtype={"zip_code": "string"}
)

print("\n[1/7] Source datasets loaded")

# --------------------------------------------------
# 2. STANDARDISE TYPES
# --------------------------------------------------

movies["movie_id"] = pd.to_numeric(
    movies["movie_id"], errors="raise"
).astype("int32")

users["user_id"] = pd.to_numeric(
    users["user_id"], errors="raise"
).astype("int32")

ratings["user_id"] = pd.to_numeric(
    ratings["user_id"], errors="raise"
).astype("int32")

ratings["movie_id"] = pd.to_numeric(
    ratings["movie_id"], errors="raise"
).astype("int32")

ratings["rating"] = pd.to_numeric(
    ratings["rating"], errors="raise"
).astype("int8")

ratings["timestamp_unix"] = pd.to_numeric(
    ratings["timestamp"], errors="raise"
).astype("int64")

# Correct interpretation: Unix seconds
ratings["timestamp_utc"] = pd.to_datetime(
    ratings["timestamp_unix"],
    unit="s",
    utc=True,
    errors="raise"
)

ratings = ratings.drop(columns=["timestamp"])

print("[2/7] Data types standardised")

# --------------------------------------------------
# 3. DATA QUALITY VALIDATION
# --------------------------------------------------

assert movies["movie_id"].is_unique, "Duplicate movie IDs"
assert users["user_id"].is_unique, "Duplicate user IDs"

assert not movies.isnull().any().any(), "Missing movie values"
assert not users.isnull().any().any(), "Missing user values"
assert not ratings.isnull().any().any(), "Missing rating values"

assert ratings["rating"].between(1, 5).all(), "Invalid ratings"

assert ratings["user_id"].isin(users["user_id"]).all(), \
    "Unknown user IDs in ratings"

assert ratings["movie_id"].isin(movies["movie_id"]).all(), \
    "Unknown movie IDs in ratings"

assert not ratings.duplicated(
    ["user_id", "movie_id"]
).any(), "Duplicate user-movie interactions"

assert ratings["timestamp_utc"].notna().all(), \
    "Invalid timestamps"

print("[3/7] Quality validation passed")

# --------------------------------------------------
# 4. CHRONOLOGICAL PER-USER SPLITTING
# --------------------------------------------------

ratings = ratings.sort_values(
    ["user_id", "timestamp_utc", "movie_id"],
    kind="mergesort"
).reset_index(drop=True)

train_indices = []
validation_indices = []
test_indices = []

for user_id, positions in ratings.groupby(
    "user_id", sort=False
).indices.items():

    positions = list(positions)
    count = len(positions)

    n_test = max(1, int(count * 0.10))
    n_validation = max(1, int(count * 0.10))
    n_train = count - n_validation - n_test

    if n_train < 1:
        raise ValueError(
            "Insufficient interaction history for user {}".format(user_id)
        )

    train_indices.extend(positions[:n_train])

    validation_indices.extend(
        positions[n_train:n_train + n_validation]
    )

    test_indices.extend(
        positions[n_train + n_validation:]
    )

train = ratings.iloc[train_indices].copy()
validation = ratings.iloc[validation_indices].copy()
test = ratings.iloc[test_indices].copy()

print("[4/7] Chronological user-level splits created")

# --------------------------------------------------
# 5. SPLIT INTEGRITY
# --------------------------------------------------

def pair_set(df):
    return set(zip(df["user_id"], df["movie_id"]))

train_pairs = pair_set(train)
validation_pairs = pair_set(validation)
test_pairs = pair_set(test)

assert not (train_pairs & validation_pairs), \
    "Train-validation leakage"

assert not (train_pairs & test_pairs), \
    "Train-test leakage"

assert not (validation_pairs & test_pairs), \
    "Validation-test leakage"

assert len(train) + len(validation) + len(test) == len(ratings), \
    "Split row accounting failed"

assert set(train["user_id"]) == set(ratings["user_id"]), \
    "Some users are missing from training"

print("[5/7] Split integrity checks passed")

# --------------------------------------------------
# 6. SAVE CANONICAL TABLES
# --------------------------------------------------

movies.to_csv(OUTPUT / "movies.csv", index=False)
users.to_csv(OUTPUT / "users.csv", index=False)

ratings.to_csv(OUTPUT / "interactions.csv", index=False)

train.to_csv(OUTPUT / "train.csv", index=False)
validation.to_csv(OUTPUT / "validation.csv", index=False)
test.to_csv(OUTPUT / "test.csv", index=False)

print("[6/7] Canonical datasets exported")

# --------------------------------------------------
# 7. QUALITY REPORT AND MANIFEST
# --------------------------------------------------

def split_summary(df):
    return {
        "rows": int(len(df)),
        "users": int(df["user_id"].nunique()),
        "movies": int(df["movie_id"].nunique()),
        "earliest_timestamp": str(df["timestamp_utc"].min()),
        "latest_timestamp": str(df["timestamp_utc"].max())
    }

report = {
    "project": "StreamSense 2.0",
    "source": "Original MovieLens-style dataset",
    "split_method": "Per-user chronological 80/10/10",
    "timestamp_format": "UTC",
    "rating_min": int(ratings["rating"].min()),
    "rating_max": int(ratings["rating"].max()),
    "source_rows": int(len(ratings)),
    "unique_users": int(ratings["user_id"].nunique()),
    "unique_movies_rated": int(ratings["movie_id"].nunique()),
    "catalogue_movies": int(len(movies)),
    "split_overlap": {
        "train_validation": 0,
        "train_test": 0,
        "validation_test": 0
    },
    "splits": {
        "train": split_summary(train),
        "validation": split_summary(validation),
        "test": split_summary(test)
    },
    "rating_distribution": {
        str(key): int(value)
        for key, value in ratings["rating"].value_counts().sort_index().items()
    },
    "quality_checks": {
        "missing_values": False,
        "duplicate_user_movie_pairs": False,
        "unknown_user_references": False,
        "unknown_movie_references": False,
        "invalid_ratings": False,
        "split_overlap": False
    }
}

with open(OUTPUT / "data_quality_report.json", "w") as f:
    json.dump(report, f, indent=4)

with open(OUTPUT / "split_manifest.json", "w") as f:
    json.dump({
        "method": "per_user_chronological",
        "train_target": 0.80,
        "validation_target": 0.10,
        "test_target": 0.10,
        "tie_breaker": "movie_id",
        "timestamp_column": "timestamp_utc",
        "note": "Actual proportions vary slightly due to integer rounding."
    }, f, indent=4)

print("[7/7] Reports and manifests saved")

# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("STREAMSENSE V2 DATA PIPELINE COMPLETED")
print("=" * 65)

for name, df in [
    ("TRAIN", train),
    ("VALIDATION", validation),
    ("TEST", test)
]:
    print(
        "{:<12} rows={:>9,} users={:>6,} movies={:>5,}".format(
            name, len(df),
            df["user_id"].nunique(),
            df["movie_id"].nunique()
        )
    )

print("\nTimestamp range:")
print(ratings["timestamp_utc"].min(), "to",
      ratings["timestamp_utc"].max())

print("\nOutput directory:")
print(OUTPUT)

print("\nAll pipeline assertions passed.")
