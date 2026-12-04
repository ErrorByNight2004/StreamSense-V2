import pandas as pd
from pathlib import Path

root = Path("data/features/v1")

for filename in [
    "movie_genres.csv",
    "user_genre_preferences.csv",
    "movie_features.csv",
    "genre_features.csv"
]:
    path = root / filename
    df = pd.read_csv(path, nrows=5)

    print("\n" + "=" * 65)
    print(filename)
    print("Columns:", list(df.columns))
    print(df.head(3).to_string(index=False))
