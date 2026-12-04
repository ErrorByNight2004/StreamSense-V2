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
