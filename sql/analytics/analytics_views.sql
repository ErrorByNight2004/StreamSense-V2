-- VIEW: monthly_rating_activity
CREATE VIEW monthly_rating_activity AS
SELECT
    substr(timestamp_utc, 1, 7) AS year_month,
    COUNT(*) AS rating_events,
    COUNT(DISTINCT user_id) AS active_users,
    COUNT(DISTINCT movie_id) AS movies_rated,
    ROUND(AVG(rating), 4) AS average_rating
FROM fact_rating
GROUP BY substr(timestamp_utc, 1, 7);


-- VIEW: user_activity_segments
CREATE VIEW user_activity_segments AS
SELECT
    activity_segment,
    COUNT(*) AS users,
    ROUND(AVG(rating_count), 2) AS average_ratings,
    ROUND(AVG(average_rating), 3) AS average_user_rating,
    ROUND(AVG(positive_rating_rate), 4) AS average_positive_rate
FROM dim_user
GROUP BY activity_segment;


-- VIEW: genre_performance
CREATE VIEW genre_performance AS
SELECT
    g.genre,
    g.catalogue_movies,
    g.training_ratings,
    g.unique_raters,
    ROUND(g.average_rating, 3) AS average_rating,
    ROUND(g.positive_rating_rate, 4) AS positive_rating_rate,
    ROUND(g.demand_per_catalogue_movie, 2) AS demand_per_movie
FROM genre_features g
ORDER BY g.training_ratings DESC;


-- VIEW: catalogue_opportunities
CREATE VIEW catalogue_opportunities AS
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
    rating_count ASC;


-- VIEW: movie_quality_leaders
CREATE VIEW movie_quality_leaders AS
SELECT
    movie_id,
    title,
    genres,
    rating_count,
    ROUND(average_rating, 3) AS average_rating,
    ROUND(weighted_rating, 3) AS weighted_rating
FROM dim_movie
WHERE rating_count >= 50
ORDER BY weighted_rating DESC;


-- VIEW: user_preference_summary
CREATE VIEW user_preference_summary AS
SELECT
    p.genre,
    COUNT(DISTINCT p.user_id) AS interested_users,
    ROUND(AVG(p.average_genre_rating), 3) AS average_genre_rating,
    ROUND(AVG(p.positive_rating_rate), 4) AS positive_rate,
    ROUND(AVG(p.preference_lift), 4) AS average_preference_lift
FROM user_genre_preferences p
GROUP BY p.genre
ORDER BY interested_users DESC;
