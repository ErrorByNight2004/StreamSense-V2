import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB = PROJECT_ROOT / "data" / "product_analytics" / "product_events.db"

VALID_EVENTS = {
    "session_start",
    "impression",
    "detail_view",
    "watchlist_add",
    "watchlist_remove",
    "session_end",
}


class ProductEventStore:

    def __init__(self, db_path=None):
        self.db_path = Path(db_path or DEFAULT_DB)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def _connect(self):
        connection = sqlite3.connect(str(self.db_path), timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize(self):
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")

            connection.execute("""
                CREATE TABLE IF NOT EXISTS product_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_key TEXT UNIQUE,
                    event_type TEXT NOT NULL,
                    event_timestamp_utc TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    user_id INTEGER NOT NULL,
                    movie_id INTEGER,
                    recommendation_rank INTEGER,
                    recommendation_strategy TEXT,
                    model_score REAL,
                    surface TEXT NOT NULL,
                    event_origin TEXT NOT NULL DEFAULT 'demo',
                    data_label TEXT NOT NULL DEFAULT 'synthetic_demo',
                    metadata_json TEXT NOT NULL DEFAULT '{}',

                    CHECK (
                        event_type IN (
                            'session_start',
                            'impression',
                            'detail_view',
                            'watchlist_add',
                            'watchlist_remove',
                            'session_end'
                        )
                    )
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_events_type
                ON product_events(event_type)
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_events_session
                ON product_events(session_id)
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_events_user
                ON product_events(user_id)
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_events_movie
                ON product_events(movie_id)
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_events_timestamp
                ON product_events(event_timestamp_utc)
            """)

    def log_event(
        self,
        event_type,
        session_id,
        user_id,
        movie_id=None,
        recommendation_rank=None,
        recommendation_strategy=None,
        model_score=None,
        surface="discover",
        event_key=None,
        metadata=None,
    ):
        if event_type not in VALID_EVENTS:
            raise ValueError("Unsupported event type: " + str(event_type))

        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")

        if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
            raise ValueError("user_id must be a positive integer.")

        if movie_id is not None:
            if isinstance(movie_id, bool) or not isinstance(movie_id, int) or movie_id <= 0:
                raise ValueError("movie_id must be a positive integer.")

        if recommendation_rank is not None:
            if recommendation_rank <= 0:
                raise ValueError("recommendation_rank must be positive.")

        if model_score is not None:
            if not isinstance(model_score, (int, float)):
                raise ValueError("model_score must be numeric.")

        if not isinstance(surface, str) or not surface.strip():
            raise ValueError("surface must be a non-empty string.")

        timestamp = datetime.now(timezone.utc).isoformat()

        metadata_json = json.dumps(
            metadata or {},
            ensure_ascii=False,
            allow_nan=False,
        )

        with self._connect() as connection:
            cursor = connection.execute("""
                INSERT OR IGNORE INTO product_events (
                    event_key,
                    event_type,
                    event_timestamp_utc,
                    session_id,
                    user_id,
                    movie_id,
                    recommendation_rank,
                    recommendation_strategy,
                    model_score,
                    surface,
                    event_origin,
                    data_label,
                    metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'demo', 'synthetic_demo', ?)
            """, (
                event_key,
                event_type,
                timestamp,
                session_id,
                user_id,
                movie_id,
                recommendation_rank,
                recommendation_strategy,
                model_score,
                surface,
                metadata_json,
            ))

            return cursor.rowcount == 1

    def log_impressions(self, session_id, user_id, recommendations, event_batch_id):
        if not isinstance(recommendations, list):
            raise ValueError("recommendations must be a list.")

        logged = 0

        with self._connect() as connection:
            for movie in recommendations:
                movie_id = int(movie["movie_id"])
                rank = int(movie["rank"])

                key = "{0}:impression:{1}".format(
                    event_batch_id,
                    movie_id,
                )

                cursor = connection.execute("""
                    INSERT OR IGNORE INTO product_events (
                        event_key,
                        event_type,
                        event_timestamp_utc,
                        session_id,
                        user_id,
                        movie_id,
                        recommendation_rank,
                        recommendation_strategy,
                        model_score,
                        surface,
                        event_origin,
                        data_label,
                        metadata_json
                    )
                    VALUES (?, 'impression', ?, ?, ?, ?, ?, ?, ?, 'discover',
                            'demo', 'synthetic_demo', '{}')
                """, (
                    key,
                    datetime.now(timezone.utc).isoformat(),
                    session_id,
                    user_id,
                    movie_id,
                    rank,
                    movie.get("recommendation_type"),
                    movie.get("model_score"),
                ))

                logged += cursor.rowcount

        return logged

    def get_event_counts(self):
        with self._connect() as connection:
            rows = connection.execute("""
                SELECT event_type, COUNT(*) AS event_count
                FROM product_events
                GROUP BY event_type
                ORDER BY event_type
            """).fetchall()

        return {
            row["event_type"]: row["event_count"]
            for row in rows
        }

    def get_overview(self):
        with self._connect() as connection:
            row = connection.execute("""
                SELECT
                    COUNT(*) AS total_events,
                    COUNT(DISTINCT session_id) AS sessions,
                    COUNT(DISTINCT user_id) AS users,
                    COUNT(DISTINCT movie_id) AS movies,
                    SUM(CASE WHEN event_type = 'impression' THEN 1 ELSE 0 END)
                        AS impressions,
                    SUM(CASE WHEN event_type = 'detail_view' THEN 1 ELSE 0 END)
                        AS detail_views,
                    SUM(CASE WHEN event_type = 'watchlist_add' THEN 1 ELSE 0 END)
                        AS watchlist_adds,
                    SUM(CASE WHEN event_type = 'watchlist_remove' THEN 1 ELSE 0 END)
                        AS watchlist_removes
                FROM product_events
            """).fetchone()

        return dict(row)

    def get_position_metrics(self):
        with self._connect() as connection:
            rows = connection.execute("""
                SELECT
                    recommendation_rank,
                    COUNT(*) AS impressions,
                    SUM(CASE WHEN EXISTS (
                        SELECT 1
                        FROM product_events d
                        WHERE d.event_type = 'detail_view'
                          AND d.session_id = i.session_id
                          AND d.movie_id = i.movie_id
                    ) THEN 1 ELSE 0 END) AS detail_views
                FROM product_events i
                WHERE event_type = 'impression'
                  AND recommendation_rank IS NOT NULL
                GROUP BY recommendation_rank
                ORDER BY recommendation_rank
            """).fetchall()

        return [dict(row) for row in rows]

    def get_recent_events(self, limit=100):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer.")

        with self._connect() as connection:
            rows = connection.execute("""
                SELECT *
                FROM product_events
                ORDER BY event_id DESC
                LIMIT ?
            """, (limit,)).fetchall()

        return [dict(row) for row in rows]

    def count_events(self):
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS n FROM product_events"
            ).fetchone()

        return row["n"]
