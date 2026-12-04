import hashlib
import sqlite3
from pathlib import Path
from datetime import datetime, timezone


EXPERIMENT_ID = "recommendation_strategy_v1"
CONTROL = "control"
TREATMENT = "treatment"


class ExperimentStore:
    """Persistent user assignment and recommendation exposure store."""

    def __init__(self, project_root=None):
        if project_root is None:
            project_root = Path(__file__).resolve().parents[3]

        self.project_root = Path(project_root)
        self.directory = self.project_root / "data" / "experimentation"
        self.directory.mkdir(parents=True, exist_ok=True)

        self.db_path = self.directory / "experiments.db"
        self.product_db_path = (
            self.project_root
            / "data"
            / "product_analytics"
            / "product_events.db"
        )
        self.initialize()

    def connect(self):
        connection = sqlite3.connect(str(self.db_path), timeout=15)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize(self):
        with self.connect() as connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS experiment_assignments (
                    experiment_id TEXT NOT NULL,
                    user_id INTEGER NOT NULL,
                    variant TEXT NOT NULL
                        CHECK (variant IN ('control', 'treatment')),
                    assigned_at_utc TEXT NOT NULL,
                    assignment_method TEXT NOT NULL DEFAULT 'stable_hash',
                    data_label TEXT NOT NULL DEFAULT 'synthetic_demo',
                    PRIMARY KEY (experiment_id, user_id)
                );

                CREATE TABLE IF NOT EXISTS experiment_exposures (
                    exposure_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    user_id INTEGER NOT NULL,
                    movie_id INTEGER NOT NULL,
                    variant TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    recommendation_rank INTEGER,
                    exposed_at_utc TEXT NOT NULL,
                    data_label TEXT NOT NULL DEFAULT 'synthetic_demo',
                    UNIQUE (
                        experiment_id,
                        session_id,
                        user_id,
                        movie_id
                    )
                );

                CREATE INDEX IF NOT EXISTS idx_exp_exposure_user
                ON experiment_exposures(user_id);

                CREATE INDEX IF NOT EXISTS idx_exp_exposure_session
                ON experiment_exposures(session_id);
            """)

    @staticmethod
    def assign_variant(user_id):
        """Stable, deterministic 50/50 assignment by user ID."""
        value = "{}:{}".format(EXPERIMENT_ID, int(user_id))
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) % 100

        return CONTROL if bucket < 50 else TREATMENT

    def get_assignment(self, user_id):
        user_id = int(user_id)
        expected = self.assign_variant(user_id)

        with self.connect() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO experiment_assignments
                (experiment_id, user_id, variant, assigned_at_utc)
                VALUES (?, ?, ?, ?)
                """,
                (
                    EXPERIMENT_ID,
                    user_id,
                    expected,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

            row = connection.execute(
                """
                SELECT variant
                FROM experiment_assignments
                WHERE experiment_id = ? AND user_id = ?
                """,
                (EXPERIMENT_ID, user_id),
            ).fetchone()

        return row["variant"]

    def record_exposures(
        self,
        user_id,
        session_id,
        variant,
        strategy,
        recommendations,
    ):
        if variant not in (CONTROL, TREATMENT):
            raise ValueError("Invalid experiment variant.")

        if not session_id:
            raise ValueError("A session ID is required.")

        now = datetime.now(timezone.utc).isoformat()
        rows = []

        for item in recommendations:
            movie_id = item.get("movie_id")
            rank = item.get("rank")

            if movie_id is None:
                continue

            rows.append((
                EXPERIMENT_ID,
                str(session_id),
                int(user_id),
                int(movie_id),
                variant,
                str(strategy),
                int(rank) if rank is not None else None,
                now,
            ))

        if not rows:
            return 0

        with self.connect() as connection:
            before = connection.total_changes

            connection.executemany(
                """
                INSERT OR IGNORE INTO experiment_exposures
                (
                    experiment_id,
                    session_id,
                    user_id,
                    movie_id,
                    variant,
                    strategy,
                    recommendation_rank,
                    exposed_at_utc
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

            return connection.total_changes - before

    def get_report(self):
        """Join exposures to existing product events by session and movie."""
        report = {
            "experiment_id": EXPERIMENT_ID,
            "assignments": [],
            "variants": [],
            "total_exposures": 0,
            "product_events_available": self.product_db_path.exists(),
        }

        with self.connect() as connection:
            assignments = connection.execute(
                """
                SELECT variant, COUNT(*) AS users
                FROM experiment_assignments
                WHERE experiment_id = ?
                GROUP BY variant
                """,
                (EXPERIMENT_ID,),
            ).fetchall()

            report["assignments"] = [
                {"variant": row["variant"], "users": row["users"]}
                for row in assignments
            ]

            if not self.product_db_path.exists():
                return report

            product_path = str(self.product_db_path).replace("'", "''")
            connection.execute(
                "ATTACH DATABASE '{}' AS product_db".format(product_path)
            )

            rows = connection.execute(
                """
                SELECT
                    e.variant,
                    COUNT(*) AS exposures,
                    COUNT(DISTINCT e.user_id) AS exposed_users,

                    SUM(
                        CASE WHEN EXISTS (
                            SELECT 1
                            FROM product_db.product_events p
                            WHERE p.session_id = e.session_id
                              AND p.user_id = e.user_id
                              AND p.movie_id = e.movie_id
                              AND p.event_type = 'detail_view'
                        ) THEN 1 ELSE 0 END
                    ) AS detail_views,

                    SUM(
                        CASE WHEN EXISTS (
                            SELECT 1
                            FROM product_db.product_events p
                            WHERE p.session_id = e.session_id
                              AND p.user_id = e.user_id
                              AND p.movie_id = e.movie_id
                              AND p.event_type = 'watchlist_add'
                        ) THEN 1 ELSE 0 END
                    ) AS watchlist_adds

                FROM experiment_exposures e
                WHERE e.experiment_id = ?
                GROUP BY e.variant
                """,
                (EXPERIMENT_ID,),
            ).fetchall()

            report["variants"] = [
                {
                    "variant": row["variant"],
                    "exposures": row["exposures"] or 0,
                    "exposed_users": row["exposed_users"] or 0,
                    "detail_views": row["detail_views"] or 0,
                    "watchlist_adds": row["watchlist_adds"] or 0,
                    "detail_rate": (
                        float(row["detail_views"] or 0)
                        / row["exposures"]
                        if row["exposures"] else 0.0
                    ),
                    "watchlist_rate": (
                        float(row["watchlist_adds"] or 0)
                        / row["exposures"]
                        if row["exposures"] else 0.0
                    ),
                }
                for row in rows
            ]

            report["total_exposures"] = sum(
                item["exposures"] for item in report["variants"]
            )

        return report
