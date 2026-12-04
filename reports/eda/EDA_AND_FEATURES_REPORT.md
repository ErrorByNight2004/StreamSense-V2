# StreamSense 2.0 - EDA and Feature Engineering

## Data boundaries

- Model features are calculated using the training split only.
- Historical product analytics use the complete interaction history.
- Historical rating events are not equivalent to product impressions, clicks,
  watch starts, or completed views.
- Activity segments are descriptive categories, not observed retention labels.

## Dataset overview

- Users: 6,040
- Catalogue movies: 3,883
- Genres: 18
- Training global mean rating: 3.6174
- Movies without training ratings: 216

## User activity segments

- Moderate activity: 3,045
- High activity: 1,954
- Power user: 955
- Low activity: 86

## Generated feature tables

- `user_features.csv`
- `movie_features.csv`
- `movie_genres.csv`
- `user_genre_preferences.csv`
- `genre_features.csv`

## Generated charts

- `rating_distribution.png`
- `monthly_activity.png`
- `genre_demand.png`
- `top_movies.png`

## Interpretation cautions

- Ratings measure explicit feedback, not passive consumption.
- Rating count is a proxy for historical activity, not session engagement.
- Genre demand is affected by catalogue size and historical exposure.
- Weighted movie rating uses a prior weight of 50.
- No revenue, CTR, retention, or watch-time outcomes are inferred from ratings.
