import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[3]
DB_PATH = ROOT / "data" / "product_analytics" / "product_events.db"


def load_data():
    if not DB_PATH.exists():
        return None

    connection = sqlite3.connect(str(DB_PATH))

    try:
        events = pd.read_sql_query("""
            SELECT
                event_id,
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
                data_label
            FROM product_events
            WHERE data_label = 'synthetic_demo'
            ORDER BY event_id
        """, connection)
    finally:
        connection.close()

    if not events.empty:
        events["event_timestamp_utc"] = pd.to_datetime(
            events["event_timestamp_utc"],
            utc=True,
            errors="coerce",
        )

    return events


def metric_value(value):
    return int(value) if pd.notna(value) else 0


def render_product_dashboard():
    st.markdown(
        """
        <div style="
            padding: 22px 24px;
            border: 1px solid rgba(139,124,255,0.25);
            border-radius: 14px;
            background: linear-gradient(
                120deg,
                rgba(139,124,255,0.13),
                rgba(19,29,49,0.65)
            );
            margin-bottom: 18px;
        ">
            <div style="font-size:27px;font-weight:700;">
                Product Analytics
            </div>
            <div style="color:#AAB5C8;font-size:14px;margin-top:6px;">
                Understand how users interact with recommendations,
                movie details and their watchlists.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        "Data source: locally generated StreamSense demo events. "
        "All interaction metrics are synthetic_demo data, not "
        "observed real-world streaming behaviour."
    )

    events = load_data()

    if events is None:
        st.error("Product analytics database was not found.")
        return

    if events.empty:
        st.info(
            "No product events have been recorded yet. "
            "Use Discover to generate demo interactions."
        )
        return

    counts = events["event_type"].value_counts().to_dict()

    impressions = metric_value(counts.get("impression", 0))
    detail_events = metric_value(counts.get("detail_view", 0))
    add_events = metric_value(counts.get("watchlist_add", 0))
    remove_events = metric_value(counts.get("watchlist_remove", 0))
    starts = metric_value(counts.get("session_start", 0))
    ends = metric_value(counts.get("session_end", 0))

    sessions = events["session_id"].nunique()
    users = events["user_id"].nunique()
    movies = events["movie_id"].nunique()

    detail_pairs = events.loc[
        events["event_type"] == "detail_view",
        ["session_id", "movie_id"],
    ].dropna().drop_duplicates()

    add_pairs = events.loc[
        events["event_type"] == "watchlist_add",
        ["session_id", "movie_id"],
    ].dropna().drop_duplicates()

    unique_detail_views = len(detail_pairs)
    unique_watchlist_adds = len(add_pairs)

    detail_rate = (
        unique_detail_views / impressions * 100
        if impressions else 0
    )

    watchlist_rate = (
        unique_watchlist_adds / unique_detail_views * 100
        if unique_detail_views else 0
    )

    # --------------------------------------------------------
    # OVERVIEW
    # --------------------------------------------------------

    st.markdown("## Product overview")

    columns = st.columns(5)

    kpis = [
        ("Total events", len(events)),
        ("Demo sessions", sessions),
        ("Unique users", users),
        ("Impressions", impressions),
        ("Detail interactions", unique_detail_views),
    ]

    for column, (label, value) in zip(columns, kpis):
        column.metric(label, "{:,}".format(value))

    columns = st.columns(4)

    columns[0].metric("Watchlist additions", add_events)
    columns[1].metric("Watchlist removals", remove_events)
    columns[2].metric("Session starts", starts)
    columns[3].metric("Session ends", ends)

    st.divider()

    # --------------------------------------------------------
    # FUNNEL
    # --------------------------------------------------------

    st.markdown("## Recommendation engagement funnel")

    st.caption(
        "Distinct session-and-movie pairs are used for detail views "
        "and watchlist additions to avoid counting repeated actions "
        "on the same movie as separate converted items."
    )

    funnel = pd.DataFrame({
        "Stage": [
            "Recommendation impressions",
            "Unique detail-view pairs",
            "Unique watchlist-add pairs",
        ],
        "Interactions": [
            impressions,
            unique_detail_views,
            unique_watchlist_adds,
        ],
    })

    left, right = st.columns([1.5, 1])

    with left:
        st.bar_chart(
            funnel.set_index("Stage"),
            horizontal=True,
            height=230,
        )

    with right:
        st.metric(
            "Detail-view association rate",
            "{:.1f}%".format(detail_rate),
        )

        st.metric(
            "Watchlist-add / detail-view rate",
            "{:.1f}%".format(watchlist_rate),
        )

        st.caption(
            "These are exploratory event ratios, not causal "
            "conversion rates. Detail views are not tied to "
            "individual impression IDs."
        )

    st.divider()

    # --------------------------------------------------------
    # POSITION PERFORMANCE
    # --------------------------------------------------------

    st.markdown("## Recommendation position performance")

    impression_events = events[
        (events["event_type"] == "impression")
        & events["recommendation_rank"].notna()
    ].copy()

    detail_events = events[
        (events["event_type"] == "detail_view")
        & events["movie_id"].notna()
    ][["session_id", "movie_id"]].drop_duplicates()

    if impression_events.empty:
        st.info("No ranked recommendation impressions available.")
    else:
        position_rows = []

        for rank, group in impression_events.groupby(
            "recommendation_rank"
        ):
            pairs = group[["session_id", "movie_id"]].drop_duplicates()

            matched = pairs.merge(
                detail_events,
                on=["session_id", "movie_id"],
                how="inner",
            )

            position_rows.append({
                "Rank": int(rank),
                "Impressions": len(group),
                "Unique items": len(pairs),
                "Detail-view associations": len(matched),
                "Association rate (%)": (
                    len(matched) / len(pairs) * 100
                    if len(pairs) else 0
                ),
            })

        position_df = pd.DataFrame(position_rows).sort_values("Rank")

        left, right = st.columns(2)

        with left:
            st.markdown("**Impressions by recommendation rank**")
            st.bar_chart(
                position_df.set_index("Rank")[["Impressions"]],
                height=280,
            )

        with right:
            st.markdown("**Detail-view association by rank**")
            st.bar_chart(
                position_df.set_index("Rank")[
                    ["Association rate (%)"]
                ],
                height=280,
            )

        st.dataframe(
            position_df.style.format({
                "Association rate (%)": "{:.1f}%",
            }),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()

    # --------------------------------------------------------
    # WATCHLIST ANALYSIS
    # --------------------------------------------------------

    st.markdown("## Watchlist behaviour")

    left, right = st.columns(2)

    with left:
        st.markdown("**Watchlist event distribution**")

        watchlist_chart = pd.DataFrame({
            "Event count": [
                add_events,
                remove_events,
            ]
        }, index=[
            "Additions",
            "Removals",
        ])

        st.bar_chart(watchlist_chart, height=240)

    with right:
        st.markdown("**Watchlist summary**")

        net_activity = add_events - remove_events

        st.metric(
            "Net add/remove events",
            "{:+,}".format(net_activity),
        )

        st.metric(
            "Unique session-movie additions",
            unique_watchlist_adds,
        )

        st.caption(
            "Net activity is the difference between add and remove "
            "events. It is not a count of currently saved movies, "
            "because watchlists are stored in Streamlit session state."
        )

    st.divider()

    # --------------------------------------------------------
    # SESSION ANALYSIS
    # --------------------------------------------------------

    st.markdown("## Session activity")

    session_rows = []

    for session_id, group in events.groupby("session_id"):
        group = group.sort_values("event_timestamp_utc")

        start_rows = group[
            group["event_type"] == "session_start"
        ]

        end_rows = group[
            group["event_type"] == "session_end"
        ]

        first_time = group["event_timestamp_utc"].min()
        last_time = group["event_timestamp_utc"].max()

        duration = (
            (last_time - first_time).total_seconds()
            if pd.notna(first_time) and pd.notna(last_time)
            else 0
        )

        session_rows.append({
            "Session ID": session_id[:12] + "...",
            "User ID": int(group["user_id"].iloc[0]),
            "Events": len(group),
            "Impressions": int(
                (group["event_type"] == "impression").sum()
            ),
            "Detail views": int(
                (group["event_type"] == "detail_view").sum()
            ),
            "Watchlist additions": int(
                (group["event_type"] == "watchlist_add").sum()
            ),
            "Started": "Yes" if not start_rows.empty else "No",
            "Ended": "Yes" if not end_rows.empty else "No",
            "Observed duration (sec)": round(duration, 1),
        })

    session_df = pd.DataFrame(session_rows).sort_values(
        "Events",
        ascending=False,
    )

    st.dataframe(
        session_df,
        use_container_width=True,
        hide_index=True,
    )

    if not session_df.empty:
        left, right = st.columns(2)

        with left:
            st.metric(
                "Sessions with recorded start",
                int((session_df["Started"] == "Yes").sum()),
            )

        with right:
            st.metric(
                "Sessions with recorded end",
                int((session_df["Ended"] == "Yes").sum()),
            )

    st.caption(
        "Session duration is the time between the first and last "
        "recorded event. It is not necessarily the actual time a "
        "person spent using the application."
    )

    st.divider()

    # --------------------------------------------------------
    # USER ACTIVITY
    # --------------------------------------------------------

    st.markdown("## User interaction analysis")

    user_rows = []

    for user_id, group in events.groupby("user_id"):
        user_rows.append({
            "User ID": int(user_id),
            "Total events": len(group),
            "Impressions": int(
                (group["event_type"] == "impression").sum()
            ),
            "Detail views": int(
                (group["event_type"] == "detail_view").sum()
            ),
            "Watchlist additions": int(
                (group["event_type"] == "watchlist_add").sum()
            ),
            "Watchlist removals": int(
                (group["event_type"] == "watchlist_remove").sum()
            ),
        })

    user_df = pd.DataFrame(user_rows).sort_values(
        "Total events",
        ascending=False,
    )

    st.dataframe(
        user_df,
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    # --------------------------------------------------------
    # PRODUCT OBSERVATIONS
    # --------------------------------------------------------

    st.markdown("## Product observations")

    observations = []

    if impressions:
        observations.append(
            "The application recorded {:,} recommendation impressions."
            .format(impressions)
        )
    else:
        observations.append(
            "No recommendation impressions have been recorded yet."
        )

    if unique_detail_views:
        observations.append(
            "{:,} distinct session-and-movie pairs reached a detail view."
            .format(unique_detail_views)
        )
    else:
        observations.append(
            "No distinct detail-view interactions have been recorded."
        )

    if unique_watchlist_adds:
        observations.append(
            "{:,} distinct session-and-movie pairs were added to "
            "watchlists.".format(unique_watchlist_adds)
        )
    else:
        observations.append(
            "No watchlist additions have been recorded."
        )

    if add_events > remove_events:
        observations.append(
            "Watchlist additions currently exceed removals by {:,} "
            "events.".format(add_events - remove_events)
        )
    elif remove_events > add_events:
        observations.append(
            "Watchlist removals currently exceed additions by {:,} "
            "events.".format(remove_events - add_events)
        )
    else:
        observations.append(
            "Watchlist additions and removals are currently balanced."
        )

    for observation in observations:
        st.markdown("- " + observation)

    st.info(
        "**Interpretation limitation:** These observations describe "
        "the recorded local demo interactions only. They do not "
        "establish customer preferences, retention, streaming time, "
        "revenue impact or production conversion performance."
    )

    # --------------------------------------------------------
    # EVENT LOG
    # --------------------------------------------------------

    st.markdown("## Recent product events")

    event_limit = st.selectbox(
        "Number of events",
        [10, 20, 50, 100],
        index=1,
        key="product_analytics_event_limit",
    )

    recent = events.sort_values(
        "event_id",
        ascending=False,
    ).head(event_limit).copy()

    recent["event_timestamp_utc"] = (
        recent["event_timestamp_utc"]
        .dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    )

    display_columns = [
        "event_id",
        "event_timestamp_utc",
        "event_type",
        "user_id",
        "movie_id",
        "recommendation_rank",
        "surface",
        "data_label",
    ]

    st.dataframe(
        recent[display_columns],
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "All dashboard queries are read-only. "
        "The underlying product event database is not modified."
    )