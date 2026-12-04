from pathlib import Path
from datetime import datetime, timezone
import hashlib
import re
import shutil
import sys

ROOT = Path.cwd()
SRC = ROOT / "src"
APP = ROOT / "apps" / "streamlit_app.py"
API = SRC / "streamsense" / "api" / "main.py"

if not APP.exists() or not API.exists():
    raise SystemExit("Run this script from the StreamSense-V2 project root.")

def backup(path):
    target = path.with_suffix(path.suffix + ".phase4.bak")
    if not target.exists():
        shutil.copy2(path, target)
    return target

def write_module(relative_path, source):
    path = SRC / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source.strip() + "\n", encoding="utf-8")
    print("Created:", path.relative_to(ROOT))

# ------------------------------------------------------------
# 1. Experiment assignment, exposure storage and reporting
# ------------------------------------------------------------

write_module(
    "streamsense/experiments/__init__.py",
    '"""StreamSense experimentation module."""'
)

write_module(
    "streamsense/experiments/experiment_store.py",
    r'''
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
'''
)

# ------------------------------------------------------------
# 2. Experimentation dashboard
# ------------------------------------------------------------

write_module(
    "streamsense/experiments/experiment_dashboard.py",
    r'''
import streamlit as st
import pandas as pd

from streamsense.experiments.experiment_store import (
    ExperimentStore,
    CONTROL,
    TREATMENT,
)


def render_experiment_dashboard():
    st.title("Experimentation")
    st.caption(
        "Recommendation strategy experiment · "
        "Persistent user-level 50/50 assignment"
    )

    store = ExperimentStore()
    report = store.get_report()

    st.info(
        "Demo experiment only. Assignments and interactions come from "
        "local StreamSense sessions using synthetic demo events. "
        "This is not a real-customer A/B test."
    )

    assignment_rows = report["assignments"]
    assignment_map = {
        row["variant"]: row["users"] for row in assignment_rows
    }

    control_users = assignment_map.get(CONTROL, 0)
    treatment_users = assignment_map.get(TREATMENT, 0)

    col1, col2, col3 = st.columns(3)
    col1.metric("Assigned users", control_users + treatment_users)
    col2.metric("Control users", control_users)
    col3.metric("Treatment users", treatment_users)

    st.markdown("### Experiment design")

    design = pd.DataFrame([
        {
            "Variant": "Control",
            "Allocation": "50%",
            "Recommendation strategy": "Binary SVD32",
        },
        {
            "Variant": "Treatment",
            "Allocation": "50%",
            "Recommendation strategy": "Bayesian popularity",
        },
    ])
    st.dataframe(design, use_container_width=True, hide_index=True)

    st.markdown("### Observed demo outcomes")

    variants = report["variants"]
    if not variants:
        st.warning(
            "No recommendation exposures have been recorded yet. "
            "Visit Discover using a known MovieLens user to begin."
        )
        return

    frame = pd.DataFrame(variants)
    frame["Variant"] = frame["variant"].map({
        CONTROL: "Control · SVD32",
        TREATMENT: "Treatment · Popularity",
    })
    frame["Detail-view rate"] = frame["detail_rate"].map(
        lambda value: "{:.2%}".format(value)
    )
    frame["Watchlist-add rate"] = frame["watchlist_rate"].map(
        lambda value: "{:.2%}".format(value)
    )

    display = frame[[
        "Variant",
        "exposed_users",
        "exposures",
        "detail_views",
        "Detail-view rate",
        "watchlist_adds",
        "Watchlist-add rate",
    ]].rename(columns={
        "exposed_users": "Exposed users",
        "exposures": "Recommendation exposures",
        "detail_views": "Detail views",
        "watchlist_adds": "Watchlist additions",
    })

    st.dataframe(display, use_container_width=True, hide_index=True)

    st.markdown("### Exposure volume")
    st.metric("Total recommendation exposures", report["total_exposures"])

    if report["total_exposures"] < 100:
        st.warning(
            "The current sample is too small for a meaningful comparison. "
            "Treat the rates as implementation checks, not evidence that "
            "one recommendation strategy performs better."
        )
    else:
        st.caption(
            "Rates are descriptive demo metrics. User-level assignment "
            "does not make this local sample representative of customers."
        )

    st.markdown("### Measurement notes")
    st.markdown(
        """
        - Randomization unit: user ID.
        - Assignment: deterministic hash, persisted in SQLite.
        - Primary metric: exposed session/movie pairs with a matching
          detail-view event divided by exposed pairs.
        - Secondary metric: exposed session/movie pairs with a matching
          watchlist-add event divided by exposed pairs.
        - Events are matched by session, user and movie.
        - A single user can generate multiple exposures; exposures are
          not independent users.
        - No statistical significance or causal claim is made.
        """
    )

    st.caption(
        "Experiment ID: {}".format(report["experiment_id"])
    )
'''
)

# ------------------------------------------------------------
# 3. Patch API: optional strategy parameter, default unchanged
# ------------------------------------------------------------

backup(API)
api_text = API.read_text(encoding="utf-8")

old_signature = (
    "    exclude_seen: bool = Query(default=True),\n"
    "):"
)

new_signature = (
    "    exclude_seen: bool = Query(default=True),\n"
    '    strategy: str = Query(default="svd32", regex="^(svd32|popularity)$"),\n'
    "):"
)

if old_signature not in api_text:
    raise SystemExit(
        "API signature anchor not found. No API changes were written."
    )

old_body = (
    "    recommendations = current_service.recommend(\n"
    "        user_id=user_id,\n"
    "        k=k,\n"
    "        exclude_seen=exclude_seen,\n"
    "    )"
)

new_body = (
    "    if strategy == 'popularity' and user_id in current_service.user_index:\n"
    "        seen = (\n"
    "            current_service.seen_by_user.get(user_id, set())\n"
    "            if exclude_seen else set()\n"
    "        )\n"
    "        recommendations = current_service._fallback_recommendations(\n"
    "            k=k,\n"
    "            exclude_movies=seen,\n"
    "        )\n"
    "        recommendations['requested_user_id'] = user_id\n"
    "        recommendations = current_service._format_output(recommendations)\n"
    "    else:\n"
    "        recommendations = current_service.recommend(\n"
    "            user_id=user_id,\n"
    "            k=k,\n"
    "            exclude_seen=exclude_seen,\n"
    "        )"
)

if old_body not in api_text:
    raise SystemExit(
        "API recommendation body anchor not found. No API changes were written."
    )

api_text = api_text.replace(old_signature, new_signature, 1)
api_text = api_text.replace(old_body, new_body, 1)
API.write_text(api_text, encoding="utf-8")
print("Patched API:", API.relative_to(ROOT))

# ------------------------------------------------------------
# 4. Patch Streamlit client helper and Discover experiment flow
# ------------------------------------------------------------

backup(APP)
app_text = APP.read_text(encoding="utf-8")

# Add imports.
import_anchor = "from streamsense.analytics.product_dashboard import render_product_dashboard"

if import_anchor not in app_text:
    raise SystemExit(
        "Product Analytics import anchor not found. "
        "API was patched and backed up; Streamlit was not changed."
    )

if "from streamsense.experiments.experiment_store import ExperimentStore" not in app_text:
    app_text = app_text.replace(
        import_anchor,
        import_anchor
        + "\nfrom streamsense.experiments.experiment_store import ExperimentStore"
        + "\nfrom streamsense.experiments.experiment_dashboard import render_experiment_dashboard",
        1,
    )

# Extend API client helper.
old_helper = '''def get_recommendations(user_id, k):
    return api_get(
        "/recommendations/{0}?k={1}&exclude_seen=true".format(
            user_id, k
        )
    )'''

new_helper = '''def get_recommendations(user_id, k, strategy="svd32"):
    return api_get(
        "/recommendations/{0}?k={1}&exclude_seen=true&strategy={2}".format(
            user_id, k, strategy
        )
    )'''

if old_helper not in app_text:
    raise SystemExit(
        "Recommendation helper anchor not found. "
        "Restore from the .phase4.bak files if necessary."
    )

app_text = app_text.replace(old_helper, new_helper, 1)

# Insert experiment assignment and strategy into Discover.
old_fetch = '''    with st.spinner("Generating recommendations..."):
        data, error = get_recommendations(user_id, count)'''

new_fetch = '''    experiment_store = ExperimentStore()
    experiment_variant = experiment_store.get_assignment(user_id)

    experiment_strategy = (
        "svd32" if experiment_variant == "control" else "popularity"
    )

    with st.spinner("Generating recommendations..."):
        data, error = get_recommendations(
            user_id, count, strategy=experiment_strategy
        )'''

if old_fetch not in app_text:
    raise SystemExit(
        "Discover recommendation-fetch anchor not found. "
        "Restore from the .phase4.bak files if necessary."
    )

app_text = app_text.replace(old_fetch, new_fetch, 1)

# Record exposure after the existing Product Analytics impression logger.
old_impression = (
    "    impressions_logged = log_recommendation_impressions("
    "user_id, recommendations, strategy)"
)

new_impression = (
    "    impressions_logged = log_recommendation_impressions("
    "user_id, recommendations, strategy)\n"
    "\n"
    "    if recommendations and st.session_state.get('ss_session_id'):\n"
    "        experiment_store.record_exposures(\n"
    "            user_id=user_id,\n"
    "            session_id=st.session_state['ss_session_id'],\n"
    "            variant=experiment_variant,\n"
    "            strategy=experiment_strategy,\n"
    "            recommendations=recommendations,\n"
    "        )"
)

if old_impression not in app_text:
    raise SystemExit(
        "Discover impression logging anchor not found. "
        "Restore from the .phase4.bak files if necessary."
    )

app_text = app_text.replace(old_impression, new_impression, 1)

# Show the active experiment arm in Discover.
banner_anchor = (
    '    strategy = data.get("recommendation_strategy", "unknown")'
)

if banner_anchor in app_text:
    app_text = app_text.replace(
        banner_anchor,
        banner_anchor
        + '\n    st.caption("Experiment: {} · Strategy: {}".format('
        + 'experiment_variant.title(), experiment_strategy))',
        1,
    )

# Add navigation page.
nav_anchor = '            "Product Analytics",'
if nav_anchor not in app_text:
    raise SystemExit("Navigation anchor not found.")

app_text = app_text.replace(
    nav_anchor,
    nav_anchor + '\n            "Experimentation",',
    1,
)

# Add router branch.
route_anchor = '''elif page == "Product Analytics":
    render_product_dashboard()'''

if route_anchor not in app_text:
    raise SystemExit("Page router anchor not found.")

app_text = app_text.replace(
    route_anchor,
    route_anchor
    + '\n\nelif page == "Experimentation":\n'
    + '    render_experiment_dashboard()',
    1,
)

APP.write_text(app_text, encoding="utf-8")
print("Patched Streamlit:", APP.relative_to(ROOT))

# ------------------------------------------------------------
# 5. Compile checks
# ------------------------------------------------------------

files_to_check = [
    SRC / "streamsense" / "experiments" / "experiment_store.py",
    SRC / "streamsense" / "experiments" / "experiment_dashboard.py",
    API,
    APP,
]

import py_compile

for path in files_to_check:
    py_compile.compile(str(path), doraise=True)
    print("Syntax OK:", path.relative_to(ROOT))

print("\nPhase 4 setup completed.")
print("Backups use the suffix .phase4.bak")
print("Experiment DB: data/experimentation/experiments.db")
print("Control = SVD32 | Treatment = Bayesian popularity")
