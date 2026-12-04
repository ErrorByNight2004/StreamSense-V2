import sys
import json
import html
import uuid
import hashlib
import os
import re
import urllib.error
import urllib.request
import urllib.parse
from pathlib import Path

import pandas as pd
import streamlit as st

# ============================================================
# STREAMSENSE 2.0
# Recommendation Intelligence & Product Decision Platform
# Python 3.8 / Streamlit 1.39 compatible
#
# This is a complete Streamlit front-end replacement.
# It does not train, modify, or overwrite any model artifacts.
# Offline metrics are read from final_test_evaluation.json.
# Catalogue ratings are calculated from train + validation only.
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from streamsense.analytics.product_events import ProductEventStore
from streamsense.analytics.product_dashboard import render_product_dashboard
from streamsense.experiments.experiment_store import ExperimentStore
from streamsense.experiments.experiment_dashboard import render_experiment_dashboard

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

APP_VERSION = "2.1.0"
API_BASE = "http://127.0.0.1:8000"

DATA_V2 = ROOT / "data" / "processed" / "v2"
CATALOGUE_PATH = DATA_V2 / "movies.csv"
TRAIN_PATH = DATA_V2 / "train.csv"
VALIDATION_PATH = DATA_V2 / "validation.csv"
EVALUATION_PATH = ROOT / "reports" / "recommendations" / "final_test_evaluation.json"

st.set_page_config(
    page_title="StreamSense 2.0 | Recommendation Intelligence",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# VISUAL SYSTEM
# ============================================================

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
  color-scheme: dark;
  --ss-bg: #080D18;
  --ss-panel: #101A2C;
  --ss-panel-2: #142139;
  --ss-border: #273754;
  --ss-text: #F4F6FC;
  --ss-muted: #9EABC2;
  --ss-purple: #9B8BFF;
  --ss-cyan: #69D4E5;
  --ss-green: #65D6A4;
  --ss-gold: #E8C978;
}

html, body, [class*="css"] {
  font-family: 'DM Sans', sans-serif;
}

.stApp {
  color: var(--ss-text);
  background:
    radial-gradient(ellipse at 8% -5%, rgba(112, 85, 220, .20), transparent 32%),
    radial-gradient(ellipse at 96% 10%, rgba(36, 158, 179, .12), transparent 27%),
    linear-gradient(180deg, #080D18 0%, #0A1020 48%, #080D18 100%);
}

[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #111B2E 0%, #0B1322 100%);
  border-right: 1px solid rgba(139, 157, 194, .16);
}

[data-testid="stSidebar"] > div:first-child {
  padding-top: 1.2rem;
}

.block-container {
  max-width: 1560px;
  padding-top: 1.65rem;
  padding-bottom: 3.5rem;
}

h1, h2, h3, h4 {
  font-family: 'Space Grotesk', sans-serif;
  letter-spacing: -.035em;
  color: #F7F8FF;
}

p, li, label {
  color: #D4DCEE;
}

a { color: #B8ADFF !important; }

.hero {
  position: relative;
  isolation: isolate;
  overflow: hidden;
  padding: 36px 40px;
  margin: 0 0 26px 0;
  border-radius: 24px;
  border: 1px solid rgba(175, 160, 255, .25);
  background:
    linear-gradient(112deg, rgba(31, 48, 87, .98), rgba(54, 39, 96, .96) 58%, rgba(16, 91, 108, .92));
  box-shadow: 0 20px 65px rgba(0,0,0,.24);
  animation: ss-rise .55s ease both;
}

.hero:before {
  content: "";
  position: absolute;
  z-index: -1;
  width: 390px;
  height: 390px;
  right: -115px;
  top: -220px;
  border-radius: 50%;
  background: rgba(172, 150, 255, .20);
  filter: blur(8px);
}

.hero:after {
  content: "";
  position: absolute;
  z-index: -1;
  width: 210px;
  height: 210px;
  right: 18%;
  bottom: -170px;
  border-radius: 50%;
  background: rgba(89, 218, 231, .13);
  filter: blur(6px);
}

.hero .eyebrow {
  color: #C8BEFF;
  font-size: .69rem;
  font-weight: 800;
  letter-spacing: .19em;
  text-transform: uppercase;
}

.hero h1 {
  color: #fff;
  font-size: clamp(2.05rem, 3.7vw, 3.25rem);
  line-height: 1.08;
  margin: .65rem 0 .55rem;
}

.hero p {
  max-width: 820px;
  margin: 0;
  color: #D7DDF0;
  font-size: 1.02rem;
  line-height: 1.65;
}

@keyframes ss-rise {
  from { opacity: 0; transform: translateY(10px); }
  to { opacity: 1; transform: translateY(0); }
}

@keyframes ss-glow {
  0%, 100% { box-shadow: 0 0 0 rgba(143, 124, 255, 0); }
  50% { box-shadow: 0 0 24px rgba(143, 124, 255, .12); }
}

.section-kicker {
  color: #B6A9FF;
  font-size: .68rem;
  font-weight: 800;
  letter-spacing: .16em;
  text-transform: uppercase;
}

.section-note, .muted {
  color: var(--ss-muted);
  font-size: .88rem;
}

.panel {
  padding: 18px 20px;
  border-radius: 16px;
  border: 1px solid var(--ss-border);
  background: linear-gradient(145deg, rgba(20,32,53,.96), rgba(14,23,40,.96));
  box-shadow: 0 12px 32px rgba(0,0,0,.13);
}

.movie-tile {
  overflow: hidden;
  padding: 11px 11px 14px;
  min-height: 100%;
  border-radius: 17px;
  border: 1px solid #293A58;
  background: linear-gradient(180deg, #15223A, #10192B);
  box-shadow: 0 9px 26px rgba(0,0,0,.16);
  transition: transform .22s ease, border-color .22s ease, box-shadow .22s ease;
}

.movie-tile:hover {
  transform: translateY(-4px);
  border-color: #9384FF;
  box-shadow: 0 16px 34px rgba(0,0,0,.24), 0 0 22px rgba(142,123,255,.10);
}

.poster-wrap {
  overflow: hidden;
  border-radius: 11px;
  background: #1B2740;
}

.poster-fallback {
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  min-height: 260px;
  padding: 17px;
  color: white;
  border-radius: 11px;
  background:
    radial-gradient(circle at 85% 12%, rgba(172,147,255,.36), transparent 30%),
    linear-gradient(145deg, #493C83, #1B4560 58%, #10182A);
}

.poster-fallback .poster-mark {
  font-size: 2.5rem;
  opacity: .92;
}

.poster-fallback .poster-title {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.08rem;
  font-weight: 700;
  line-height: 1.14;
}

.poster-fallback .poster-genre {
  font-size: .66rem;
  text-transform: uppercase;
  letter-spacing: .13em;
  opacity: .78;
}

.movie-title {
  color: #F6F7FC;
  font-weight: 800;
  font-size: .96rem;
  line-height: 1.35;
  min-height: 2.55rem;
  margin: .72rem 0 .4rem;
}

.genre-tag {
  display: inline-block;
  color: #CAD5E9;
  background: #202E48;
  border: 1px solid #354866;
  border-radius: 6px;
  padding: 4px 7px;
  margin: 2px 4px 2px 0;
  font-size: .65rem;
}

.rating-line {
  color: var(--ss-gold);
  font-weight: 750;
  font-size: .81rem;
  margin: .48rem 0 .6rem;
}

.rank-line {
  color: #B8ACFF;
  font-size: .67rem;
  font-weight: 850;
  letter-spacing: .12em;
  text-transform: uppercase;
  margin-top: .55rem;
}

div[data-testid="stMetric"] {
  min-height: 108px;
  background: linear-gradient(145deg, #142139, #101A2D);
  border: 1px solid #2A3A58;
  border-radius: 14px;
  padding: 15px 17px;
  box-shadow: 0 8px 22px rgba(0,0,0,.12);
}

div[data-testid="stMetricLabel"] {
  color: #AAB8D0;
  font-weight: 600;
}

div[data-testid="stMetricValue"] {
  color: #F6F7FF;
  font-family: 'Space Grotesk', sans-serif;
}

.stButton button, .stDownloadButton button {
  border-radius: 10px;
  min-height: 2.45rem;
  font-weight: 700;
  border: 1px solid #344766;
  transition: all .18s ease;
}

.stButton button:hover, .stDownloadButton button:hover {
  border-color: #A293FF;
  color: white;
  transform: translateY(-1px);
}

.stButton button[kind="primary"] {
  background: linear-gradient(105deg, #7664E8, #438DAE);
  border: 0;
}

.stTextInput input, .stNumberInput input, .stSelectbox [data-baseweb="select"] {
  background: #111D31;
  border-color: #314361;
  border-radius: 9px;
}

div[data-testid="stDataFrame"] {
  border: 1px solid #2B3B59;
  border-radius: 12px;
  overflow: hidden;
}

div[data-testid="stAlert"] {
  border-radius: 12px;
}

.stTabs [data-baseweb="tab-list"] {
  gap: 8px;
  border-bottom: 1px solid #2A3A58;
}

.stTabs [data-baseweb="tab"] {
  border-radius: 8px 8px 0 0;
}

hr { border-color: #2A3A58; }

div[data-testid="stExpander"] {
  border: 1px solid #2B3B59;
  border-radius: 12px;
  background: rgba(16,26,44,.62);
}

footer { visibility: hidden; }

@media (prefers-reduced-motion: reduce) {
  *, *:before, *:after {
    animation-duration: .01ms !important;
    transition-duration: .01ms !important;
  }
}
</style>
""",
    unsafe_allow_html=True,
)

# ============================================================
# SESSION STATE AND EVENT TRACKING
# ============================================================

@st.cache_resource
def get_event_store():
    return ProductEventStore()


event_store = get_event_store()


def initialize_session():
    defaults = {
        "ss_session_id": uuid.uuid4().hex,
        "ss_session_ended": False,
        "ss_session_started": False,
        "ss_watchlists": {},
        "ss_selected_movie": None,
        "ss_catalogue_page": 1,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_session()


def current_watchlist(user_id):
    key = str(int(user_id))
    if key not in st.session_state.ss_watchlists:
        st.session_state.ss_watchlists[key] = set()
    return st.session_state.ss_watchlists[key]


def log_product_event(
    event_type,
    user_id,
    movie_id=None,
    rank=None,
    strategy=None,
    model_score=None,
    surface="discover",
    metadata=None,
):
    if st.session_state.ss_session_ended:
        return False

    return event_store.log_event(
        event_type=event_type,
        session_id=st.session_state.ss_session_id,
        user_id=int(user_id),
        movie_id=int(movie_id) if movie_id is not None else None,
        recommendation_rank=int(rank) if rank is not None else None,
        recommendation_strategy=strategy,
        model_score=float(model_score) if model_score is not None else None,
        surface=surface,
        event_key="{}:{}".format(event_type, uuid.uuid4().hex),
        metadata=metadata or {},
    )


def start_session(user_id):
    if st.session_state.ss_session_started or st.session_state.ss_session_ended:
        return

    event_store.log_event(
        event_type="session_start",
        session_id=st.session_state.ss_session_id,
        user_id=int(user_id),
        surface="app",
        event_key=st.session_state.ss_session_id + ":session_start",
        metadata={"source": "streamlit_demo"},
    )
    st.session_state.ss_session_started = True


def end_session(user_id):
    if st.session_state.ss_session_ended:
        return

    event_store.log_event(
        event_type="session_end",
        session_id=st.session_state.ss_session_id,
        user_id=int(user_id),
        surface="app",
        event_key=st.session_state.ss_session_id + ":session_end",
        metadata={"source": "explicit_user_action"},
    )
    st.session_state.ss_session_ended = True


def start_new_session(user_id):
    st.session_state.ss_session_id = uuid.uuid4().hex
    st.session_state.ss_session_ended = False
    st.session_state.ss_session_started = False
    st.session_state.pop("ss_last_impression_batch", None)
    start_session(user_id)


def log_recommendation_impressions(user_id, recommendations):
    if st.session_state.ss_session_ended or not recommendations:
        return 0

    payload = {
        "session_id": st.session_state.ss_session_id,
        "user_id": int(user_id),
        "recommendations": [
            {"movie_id": int(m["movie_id"]), "rank": int(m["rank"])}
            for m in recommendations
        ],
    }

    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    batch_id = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:32]

    if st.session_state.get("ss_last_impression_batch") == batch_id:
        return 0

    logged = event_store.log_impressions(
        session_id=st.session_state.ss_session_id,
        user_id=int(user_id),
        recommendations=recommendations,
        event_batch_id=batch_id,
    )
    st.session_state.ss_last_impression_batch = batch_id
    return logged


# ============================================================
# API CLIENT
# ============================================================

@st.cache_data(ttl=45, show_spinner=False)
def _get_api_json(path):
    request = urllib.request.Request(
        API_BASE + path,
        headers={"Accept": "application/json"},
        method="GET",
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


def api_get(path):
    try:
        return _get_api_json(path), None
    except Exception as exc:
        return None, str(exc)


def get_recommendations(user_id, k, strategy="svd32"):
    return api_get(
        "/recommendations/{}?k={}&exclude_seen=true&strategy={}".format(
            int(user_id), int(k), urllib.parse.quote(str(strategy))
        )
    )


def get_user_summary(user_id):
    return api_get("/users/{}/summary".format(int(user_id)))


def get_health():
    return api_get("/health")


def show_api_error(error):
    st.error("The recommendation API could not be reached.")
    st.code(str(error))
    st.info(
        "Start FastAPI in a separate PowerShell window:\n\n"
        "python -m uvicorn streamsense.api.main:app "
        "--app-dir .\\src --host 127.0.0.1 --port 8000"
    )


# ============================================================
# DATA LOADERS
# ============================================================

@st.cache_data(ttl=600, show_spinner=False)
def load_catalogue():
    """Load catalogue and calculate ratings using train + validation only."""

    for path, label in [
        (CATALOGUE_PATH, "Catalogue"),
        (TRAIN_PATH, "Training data"),
        (VALIDATION_PATH, "Validation data"),
    ]:
        if not path.exists():
            return None, "{} file not found: {}".format(label, path)

    try:
        frame = pd.read_csv(CATALOGUE_PATH)
        required = {"movie_id", "title", "genres"}

        if not required.issubset(set(frame.columns)):
            return None, "Catalogue must contain movie_id, title and genres."

        frame["movie_id"] = pd.to_numeric(frame["movie_id"], errors="coerce")
        frame = frame.dropna(subset=["movie_id", "title"]).copy()
        frame["movie_id"] = frame["movie_id"].astype(int)
        frame["genres"] = frame["genres"].fillna("Unknown").astype(str)

        usecols = ["movie_id", "rating"]
        train = pd.read_csv(TRAIN_PATH, usecols=usecols)
        validation = pd.read_csv(VALIDATION_PATH, usecols=usecols)
        interactions = pd.concat([train, validation], ignore_index=True)

        interactions["movie_id"] = pd.to_numeric(
            interactions["movie_id"], errors="coerce"
        )
        interactions["rating"] = pd.to_numeric(
            interactions["rating"], errors="coerce"
        )
        interactions = interactions.dropna(subset=["movie_id", "rating"])
        interactions["movie_id"] = interactions["movie_id"].astype(int)
        interactions["is_positive"] = (
            interactions["rating"] >= 4.0
        ).astype(int)

        summary = (
            interactions.groupby("movie_id")
            .agg(
                average_rating=("rating", "mean"),
                rating_count=("rating", "size"),
                positive_count=("is_positive", "sum"),
            )
            .reset_index()
        )

        frame = frame.merge(
            summary,
            on="movie_id",
            how="left",
            validate="one_to_one",
        )
        frame["rating_count"] = frame["rating_count"].fillna(0).astype(int)
        frame["positive_count"] = frame["positive_count"].fillna(0).astype(int)

        return frame, None

    except Exception as exc:
        return None, "Catalogue loading failed: {}".format(exc)


@st.cache_data(ttl=600, show_spinner=False)
def load_final_evaluation():
    if not EVALUATION_PATH.exists():
        raise FileNotFoundError(
            "Final evaluation file not found: {}".format(EVALUATION_PATH)
        )
    with open(EVALUATION_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# POSTER LOOKUP
# ============================================================


def get_tmdb_key():
    key = os.environ.get("TMDB_API_KEY")
    try:
        key = st.secrets.get("TMDB_API_KEY", key)
    except Exception:
        pass
    return str(key).strip() if key else None


def extract_movie_year(title):
    match = re.search(r"\((\d{4})\)\s*$", str(title))
    return int(match.group(1)) if match else None


def normalize_movie_title(title):
    return re.sub(r"[^a-z0-9]+", "", str(title).casefold())


@st.cache_data(ttl=86400, show_spinner=False)
def _lookup_tmdb_poster(title, year, api_key):
    if not api_key:
        return None

    try:
        params = urllib.parse.urlencode({
            "api_key": api_key,
            "query": title,
            "include_adult": "false"
        })

        url = "https://api.themoviedb.org/3/search/movie?" + params
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "StreamSense/2.1"}
        )

        with urllib.request.urlopen(request, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))

        results = payload.get("results", [])
        if not results:
            return None

        target = normalize_movie_title(title)
        chosen = None

        # Prefer an exact title and release year match.
        for result in results:
            result_title = normalize_movie_title(result.get("title", ""))
            release_date = result.get("release_date", "")
            result_year = int(release_date[:4]) if len(release_date) >= 4 and release_date[:4].isdigit() else None

            if result_title == target and (year is None or result_year == year):
                chosen = result
                break

        # If year matching fails, prefer an exact title match.
        if chosen is None:
            for result in results:
                if normalize_movie_title(result.get("title", "")) == target:
                    chosen = result
                    break

        if chosen is None:
            chosen = results[0]

        poster_path = chosen.get("poster_path")
        if not poster_path:
            return None

        return "https://image.tmdb.org/t/p/w500" + poster_path

    except urllib.error.HTTPError as error:
        print("TMDB HTTP error:", error.code, error.reason)
    except urllib.error.URLError as error:
        print("TMDB connection error:", error.reason)
    except Exception as error:
        print("TMDB poster lookup error:", repr(error))

    return None


def get_movie_poster(title):
    api_key = get_tmdb_key()
    if not api_key:
        print("TMDB poster lookup skipped: API key not found.")
        return None

    year = extract_movie_year(title)
    clean_title = re.sub(r"\s*\(\d{4}\)\s*$", "", str(title)).strip()

    return _lookup_tmdb_poster(clean_title, year, api_key)


def poster_fallback(title, genres="", height=260):
    safe_title = html.escape(str(title))
    safe_genres = html.escape(str(genres)[:70])

    st.markdown(
        f"""
        <div style="
            height:{height}px;
            border-radius:12px;
            background:linear-gradient(145deg,#202943,#101827);
            display:flex;
            flex-direction:column;
            justify-content:center;
            align-items:center;
            padding:16px;
            text-align:center;
            border:1px solid rgba(255,255,255,0.08);
        ">
            <div style="font-size:38px;margin-bottom:12px;">??</div>
            <div style="font-weight:700;color:#f1f5f9;font-size:15px;">
                {safe_title}
            </div>
            <div style="font-size:11px;color:#94a3b8;margin-top:8px;">
                {safe_genres}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_poster(title, genres="", height=260):
    poster_url = get_movie_poster(str(title))

    if poster_url:
        try:
            st.image(poster_url, use_container_width=True)
            return
        except Exception as error:
            print("TMDB image display error:", repr(error))

    poster_fallback(title, genres, height)


def movie_rating_text(movie):
    rating = movie.get("average_rating")
    count = movie.get("rating_count", 0)

    try:
        count = int(count or 0)
    except (TypeError, ValueError):
        count = 0

    try:
        if rating is None or pd.isna(rating) or count == 0:
            return "No training/validation ratings"
        return "★ {:.2f} / 5 · {:,} ratings".format(float(rating), count)
    except (TypeError, ValueError):
        return "Rating unavailable"


# ============================================================
# SHARED PRESENTATION COMPONENTS
# ============================================================

def render_hero(title, subtitle, eyebrow="STREAMSENSE 2.0 · RECOMMENDATION INTELLIGENCE"):
    st.markdown(
        (
            '<div class="hero">'
            '<div class="eyebrow">{}</div>'
            '<h1>{}</h1>'
            '<p>{}</p>'
            '</div>'
        ).format(
            html.escape(eyebrow),
            html.escape(title),
            html.escape(subtitle),
        ),
        unsafe_allow_html=True,
    )


def render_movie_tile(movie, user_id, rank=None, strategy=None, surface="discover"):
    movie_id = int(movie.get("movie_id", 0))
    title = str(movie.get("title", "Untitled"))
    genres = str(movie.get("genres", "Unknown"))
    watchlist = current_watchlist(user_id)

    with st.container():
        st.markdown('<div class="movie-tile">', unsafe_allow_html=True)
        render_poster(title, genres)
        if rank is not None:
            st.markdown(
                '<div class="rank-line">#{:02d} · RECOMMENDED</div>'.format(int(rank)),
                unsafe_allow_html=True,
            )
        st.markdown(
            '<div class="movie-title">{}</div>'.format(html.escape(title)),
            unsafe_allow_html=True,
        )
        tags = "".join(
            '<span class="genre-tag">{}</span>'.format(html.escape(g.strip()))
            for g in genres.split("|")[:3]
            if g.strip()
        )
        st.markdown(tags, unsafe_allow_html=True)
        st.markdown(
            '<div class="rating-line">{}</div>'.format(
                html.escape(movie_rating_text(movie))
            ),
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        detail_col, save_col = st.columns(2)

        with detail_col:
            if st.button(
                "Details",
                key="detail_{}_{}".format(surface, movie_id),
                use_container_width=True,
            ):
                st.session_state.ss_selected_movie = {
                    "movie": dict(movie),
                    "rank": rank,
                    "strategy": strategy,
                    "surface": surface,
                }
                if rank is not None:
                    log_product_event(
                        "detail_view",
                        user_id,
                        movie_id,
                        rank,
                        strategy,
                        movie.get("model_score"),
                        surface=surface,
                        metadata={"interaction": "explicit_detail_open"},
                    )
                st.rerun()

        with save_col:
            saved = movie_id in watchlist
            if st.button(
                "Saved ✓" if saved else "+ Watchlist",
                key="save_{}_{}".format(surface, movie_id),
                use_container_width=True,
                disabled=saved,
            ):
                watchlist.add(movie_id)
                log_product_event(
                    "watchlist_add",
                    user_id,
                    movie_id,
                    rank,
                    strategy,
                    movie.get("model_score"),
                    surface=surface,
                    metadata={"interaction": "watchlist_add"},
                )
                st.rerun()


def render_selected_movie(user_id):
    selected = st.session_state.get("ss_selected_movie")
    if not selected:
        return

    movie = selected["movie"]
    with st.container(border=True):
        st.markdown("### Selected movie")
        left, right = st.columns([1, 2])
        with left:
            render_poster(
                movie.get("title", "Movie"),
                movie.get("genres", "Unknown"),
                300,
            )
        with right:
            st.subheader(str(movie.get("title", "Untitled")))
            st.markdown(
                "**Genres:** {}".format(
                    str(movie.get("genres", "Unknown")).replace("|", " · ")
                )
            )
            st.markdown("**Rating:** {}".format(movie_rating_text(movie)))
            if selected.get("rank") is not None:
                st.metric("Recommendation rank", "#{}".format(selected["rank"]))
            if movie.get("model_score") is not None:
                st.metric(
                    "Model ranking score",
                    "{:.4f}".format(float(movie["model_score"])),
                )
                st.caption(
                    "A ranking score is not a probability or confidence value."
                )
            st.caption(
                "Strategy: {}".format(
                    movie.get(
                        "recommendation_type",
                        selected.get("strategy", "catalogue"),
                    )
                )
            )
            if st.button("Close details", key="close_movie_detail"):
                st.session_state.ss_selected_movie = None
                st.rerun()


def render_movie_grid(movies, user_id, surface="catalogue", columns_per_row=3):
    if movies is None or len(movies) == 0:
        st.info("No movies to display.")
        return

    for start in range(0, len(movies), columns_per_row):
        cols = st.columns(columns_per_row)
        for offset, col in enumerate(cols):
            idx = start + offset
            if idx >= len(movies):
                continue
            movie = movies[idx]
            with col:
                render_movie_tile(
                    movie,
                    user_id,
                    rank=movie.get("rank"),
                    strategy=movie.get("recommendation_type"),
                    surface=surface,
                )


def render_footer():
    st.divider()
    st.caption(
        "STREAMSENSE 2.0 · Local recommendation intelligence demo · "
        "Model artifacts and offline evaluation are read-only."
    )


# ============================================================
# DISCOVER
# ============================================================

def page_discover(user_id):
    render_hero(
        "Discover something worth watching.",
        "A personalized discovery experience powered by recommendation intelligence.",
    )

    health, health_error = get_health()
    if health_error:
        show_api_error(health_error)
        return

    a, b, c = st.columns(3)
    a.metric("Catalogue", "{:,}".format(health.get("movies", 0)))
    b.metric("Dataset users", "{:,}".format(health.get("users", 0)))
    c.metric("Recommendation model", str(health.get("model", "Available")))

    left, right = st.columns([3, 1])
    with left:
        st.subheader("Picked for your next movie night")
        st.markdown(
            '<div class="section-note">Ranked from the available MovieLens rating history.</div>',
            unsafe_allow_html=True,
        )
    with right:
        count = st.selectbox("Recommendations", [6, 9, 12, 20], index=1)

    experiment_store = ExperimentStore()
    experiment_variant = experiment_store.get_assignment(user_id)
    experiment_strategy = "svd32" if experiment_variant == "control" else "popularity"

    with st.spinner("Finding movies for you..."):
        data, error = get_recommendations(user_id, count, experiment_strategy)

    if error:
        show_api_error(error)
        return

    recommendations = data.get("recommendations", [])
    if not recommendations:
        st.warning("No recommendations are currently available.")
        return

    strategy = data.get("recommendation_strategy", "unknown")
    log_recommendation_impressions(user_id, recommendations)

    if not st.session_state.ss_session_ended:
        experiment_store.record_exposures(
            user_id=user_id,
            session_id=st.session_state.ss_session_id,
            variant=experiment_variant,
            strategy=experiment_strategy,
            recommendations=recommendations,
        )

    if strategy == "personalized_svd32":
        st.success("Personalized discovery · Binary SVD32")
    elif strategy == "popularity_fallback":
        st.info("Popularity fallback is active for this user.")

    st.caption(
        "Experiment assignment: {} · serving strategy: {}".format(
            str(experiment_variant).title(), experiment_strategy
        )
    )

    featured = recommendations[0]
    st.markdown("#### Featured recommendation")

    with st.container(border=True):
        f1, f2 = st.columns([1, 2])
        with f1:
            render_poster(
                featured.get("title", "Featured movie"),
                featured.get("genres", "Unknown"),
                330,
            )
        with f2:
            st.markdown('<div class="section-kicker">YOUR TOP MATCH</div>', unsafe_allow_html=True)
            st.markdown("## {}".format(str(featured.get("title", "Untitled"))))
            st.markdown(str(featured.get("genres", "Unknown")).replace("|", " · "))
            st.markdown(
                '<div class="rating-line">{}</div>'.format(
                    html.escape(movie_rating_text(featured))
                ),
                unsafe_allow_html=True,
            )
            st.caption(
                "Rank #{} · {}".format(
                    featured.get("rank", 1),
                    featured.get("recommendation_type", strategy),
                )
            )

            x, y = st.columns(2)
            with x:
                if st.button(
                    "View featured details",
                    key="featured_detail",
                    type="primary",
                    use_container_width=True,
                ):
                    st.session_state.ss_selected_movie = {
                        "movie": dict(featured),
                        "rank": featured.get("rank", 1),
                        "strategy": strategy,
                        "surface": "discover",
                    }
                    log_product_event(
                        "detail_view",
                        user_id,
                        featured.get("movie_id"),
                        featured.get("rank", 1),
                        strategy,
                        featured.get("model_score"),
                        metadata={"interaction": "featured_detail"},
                    )
                    st.rerun()

            with y:
                featured_id = int(featured["movie_id"])
                if featured_id in current_watchlist(user_id):
                    st.button(
                        "Already saved ✓",
                        key="featured_saved",
                        disabled=True,
                        use_container_width=True,
                    )
                elif st.button(
                    "+ Add to watchlist",
                    key="featured_save",
                    use_container_width=True,
                ):
                    current_watchlist(user_id).add(featured_id)
                    log_product_event(
                        "watchlist_add",
                        user_id,
                        featured_id,
                        featured.get("rank", 1),
                        strategy,
                        featured.get("model_score"),
                    )
                    st.rerun()

    render_selected_movie(user_id)

    st.markdown("#### More recommendations")
    render_movie_grid(
        recommendations[1:],
        user_id,
        surface="discover",
        columns_per_row=3,
    )

    st.divider()
    st.subheader("Your demo watchlist")
    watchlist = current_watchlist(user_id)

    if not watchlist:
        st.caption("No saved titles yet. Use the Watchlist buttons to save movies.")
    else:
        catalogue, cat_error = load_catalogue()
        if cat_error:
            st.warning(cat_error)
        else:
            saved = catalogue[catalogue["movie_id"].isin(sorted(watchlist))]
            if saved.empty:
                st.caption("No saved catalogue records are available.")
            else:
                for _, row in saved.iterrows():
                    a, b = st.columns([4, 1])
                    with a:
                        st.markdown("**{}**".format(row["title"]))
                        st.caption(str(row["genres"]).replace("|", " · "))
                    with b:
                        if st.button(
                            "Remove",
                            key="remove_saved_{}".format(int(row["movie_id"])),
                        ):
                            watchlist.remove(int(row["movie_id"]))
                            log_product_event(
                                "watchlist_remove",
                                user_id,
                                int(row["movie_id"]),
                                surface="watchlist",
                            )
                            st.rerun()


# ============================================================
# PROFILE
# ============================================================

def page_profile(user_id):
    render_hero(
        "Your profile",
        "A snapshot of the rating history powering your recommendations.",
    )

    summary, error = get_user_summary(user_id)
    if error:
        show_api_error(error)
        return

    if not summary.get("known_user", False):
        st.info(
            "This ID is not in the MovieLens dataset. "
            "Recommendations use the popularity fallback."
        )
        a, b = st.columns(2)
        a.metric("Movies rated", 0)
        b.metric("Recommendation strategy", "Popularity fallback")
        return

    a, b, c = st.columns(3)
    a.metric("Movies rated", "{:,}".format(summary.get("rated_movies", 0)))
    b.metric(
        "Average rating",
        "{:.2f} / 5".format(float(summary.get("average_rating", 0))),
    )
    c.metric("Positive ratings", "{:,}".format(summary.get("positive_ratings", 0)))

    st.subheader("Your recommendation profile")
    with st.container(border=True):
        st.markdown(
            "**{}**".format(
                summary.get("recommendation_strategy", "Personalized recommendations")
            )
        )
        st.caption(
            "Recommendations use historical ratings, not live watch-time behaviour."
        )

    rated = int(summary.get("rated_movies", 0))
    positive = int(summary.get("positive_ratings", 0))
    if rated:
        st.subheader("Rating signal")
        chart = pd.DataFrame(
            {
                "Rating group": ["Positive ratings", "Other ratings"],
                "Movies": [positive, max(0, rated - positive)],
            }
        ).set_index("Rating group")
        st.bar_chart(chart, use_container_width=True)

    st.subheader("Your demo watchlist")
    watchlist = current_watchlist(user_id)
    if not watchlist:
        st.caption("No saved titles in this browser session.")
    else:
        catalogue, error = load_catalogue()
        if error:
            st.warning(error)
        else:
            saved = catalogue[catalogue["movie_id"].isin(sorted(watchlist))]
            display_cols = [
                c for c in [
                    "movie_id", "title", "genres",
                    "average_rating", "rating_count",
                ] if c in saved.columns
            ]
            st.dataframe(
                saved[display_cols],
                use_container_width=True,
                hide_index=True,
            )


# ============================================================
# CATALOGUE
# ============================================================

def page_catalogue(user_id):
    render_hero(
        "Explore the catalogue.",
        "Search the movie library, filter by genre and inspect catalogue signals.",
    )

    catalogue, error = load_catalogue()
    if error:
        st.error(error)
        return

    total_movies = len(catalogue)
    rated_movies = int((catalogue["rating_count"] > 0).sum())
    x, y, z = st.columns(3)
    x.metric("Movies available", "{:,}".format(total_movies))
    y.metric("Movies with rating history", "{:,}".format(rated_movies))
    z.metric("No train/validation ratings", "{:,}".format(total_movies - rated_movies))

    search_col, genre_col, sort_col = st.columns([2, 1, 1])
    with search_col:
        search = st.text_input("Search titles", placeholder="Try The Godfather...")
    genre_values = sorted(
        set(
            genre
            for value in catalogue["genres"].astype(str)
            for genre in value.split("|")
            if genre and genre != "(No genres listed)"
        )
    )
    with genre_col:
        selected_genre = st.selectbox("Genre", ["All genres"] + genre_values)
    with sort_col:
        sort = st.selectbox("Sort", ["Title A–Z", "Title Z–A"])

    filtered = catalogue.copy()
    if search.strip():
        filtered = filtered[
            filtered["title"].str.contains(search.strip(), case=False, na=False)
        ]
    if selected_genre != "All genres":
        filtered = filtered[
            filtered["genres"].str.contains(
                selected_genre, case=False, regex=False, na=False
            )
        ]

    filtered = filtered.sort_values(
        "title",
        ascending=(sort == "Title A–Z"),
    )

    st.caption("{:,} matching titles".format(len(filtered)))
    if filtered.empty:
        st.warning("No movies match those filters.")
        return

    page_size = 18
    total_pages = max(1, (len(filtered) + page_size - 1) // page_size)
    page_number = st.number_input(
        "Catalogue page",
        min_value=1,
        max_value=total_pages,
        value=min(
            int(st.session_state.get("ss_catalogue_page", 1)),
            total_pages,
        ),
        step=1,
    )
    st.session_state.ss_catalogue_page = int(page_number)

    page_frame = filtered.iloc[
        (int(page_number) - 1) * page_size:
        int(page_number) * page_size
    ]

    movie_dicts = []
    for _, row in page_frame.iterrows():
        movie_dicts.append(
            {
                "movie_id": int(row["movie_id"]),
                "title": row["title"],
                "genres": row["genres"],
                "average_rating": row.get("average_rating"),
                "rating_count": int(row["rating_count"]),
                "positive_count": int(row["positive_count"]),
            }
        )

    render_movie_grid(
        movie_dicts,
        user_id,
        surface="catalogue",
        columns_per_row=3,
    )
    render_selected_movie(user_id)


# ============================================================
# MODEL INSIGHTS
# ============================================================

def page_insights():
    render_hero(
        "Recommendation intelligence.",
        "A transparent offline evaluation of the locked Binary SVD32 champion model.",
    )

    try:
        evaluation = load_final_evaluation()
    except Exception as exc:
        st.error("Could not load the final evaluation report.")
        st.code(str(exc))
        return

    if evaluation.get("test_set_used_for_tuning") is not False:
        st.error(
            "Evaluation integrity check failed: test-set tuning status is not valid."
        )
        return

    if evaluation.get("model_selection_completed_on_validation") is not True:
        st.error(
            "Evaluation integrity check failed: model selection provenance is invalid."
        )
        return

    models = {
        item["model"]: item
        for item in evaluation.get("model_comparison", [])
    }
    champion = models.get("binary_svd_32")
    baseline = models.get("item_item_cf")

    if champion is None or baseline is None:
        st.error("The evaluation report is missing a comparison model.")
        return

    st.info(
        "These are held-out offline test metrics. They are not live engagement, "
        "retention, revenue or business outcomes."
    )

    a, b, c, d = st.columns(4)
    a.metric("Evaluation users", "{:,}".format(evaluation["evaluation_users"]))
    b.metric("Training interactions", "{:,}".format(evaluation["training_interactions"]))
    c.metric("Latent factors", str(evaluation["svd_dimensions"]))
    d.metric("Explained variance", "{:.2%}".format(evaluation["svd_explained_variance"]))

    # Champion and baseline metric comparison.
    metric_specs = [
        ("Precision @10", "precision_at_10"),
        ("Recall @10", "recall_at_10"),
        ("NDCG @10", "ndcg_at_10"),
        ("MAP @10", "map_at_10"),
        ("Hit Rate @10", "hit_rate_at_10"),
        ("Catalogue coverage", "catalogue_coverage"),
    ]

    comparison_rows = []
    for label, key in metric_specs:
        comparison_rows.append(
            {
                "Metric": label,
                "Binary SVD32": float(champion[key]),
                "Item-item CF": float(baseline[key]),
                "Absolute lift": float(champion[key]) - float(baseline[key]),
            }
        )

    comparison = pd.DataFrame(comparison_rows)
    st.subheader("Champion vs baseline")
    st.caption(
        "Higher values indicate stronger ranking performance or broader catalogue reach."
    )

    chart_frame = comparison.set_index("Metric")[
        ["Binary SVD32", "Item-item CF"]
    ]
    st.bar_chart(chart_frame, use_container_width=True)

    # Use plain numeric values rather than Pandas Styler to maximize
    # compatibility with Streamlit 1.39's dataframe renderer.
    display_comparison = comparison.copy()
    for col in ["Binary SVD32", "Item-item CF", "Absolute lift"]:
        display_comparison[col] = display_comparison[col].map(
            lambda value: "{:.4f} ({:.2%})".format(value, value)
        )
    st.dataframe(
        display_comparison,
        use_container_width=True,
        hide_index=True,
    )

    # Catalogue reach.
    st.subheader("Catalogue reach")
    ca, cb, cc = st.columns(3)
    ca.metric(
        "SVD32 unique movies",
        "{:,}".format(champion["unique_recommended_movies"]),
    )
    cb.metric(
        "Item-item CF unique movies",
        "{:,}".format(baseline["unique_recommended_movies"]),
    )
    cc.metric(
        "Coverage advantage",
        "+{:.2f} pp".format(
            100.0 * (
                float(champion["catalogue_coverage"])
                - float(baseline["catalogue_coverage"])
            )
        ),
    )

    coverage_frame = pd.DataFrame(
        {
            "Model": ["Binary SVD32", "Item-item CF"],
            "Unique recommended movies": [
                champion["unique_recommended_movies"],
                baseline["unique_recommended_movies"],
            ],
            "Catalogue coverage": [
                champion["catalogue_coverage"],
                baseline["catalogue_coverage"],
            ],
        }
    )
    st.dataframe(
        coverage_frame,
        use_container_width=True,
        hide_index=True,
    )

    # Paired bootstrap.
    st.subheader("Paired user-level bootstrap")
    st.caption(
        "{:,} resamples · {:,} users compared per metric".format(
            evaluation.get("bootstrap_iterations", 0),
            evaluation.get("evaluation_users", 0),
        )
    )

    bootstrap_results = evaluation.get("bootstrap_results", {})
    bootstrap_labels = [
        ("Precision @10", "precision_at_10"),
        ("Recall @10", "recall_at_10"),
        ("NDCG @10", "ndcg_at_10"),
        ("MAP @10", "map_at_10"),
        ("Hit Rate @10", "hit_rate_at_10"),
    ]

    bootstrap_rows = []
    for label, key in bootstrap_labels:
        result = bootstrap_results.get(key)
        if not result:
            continue
        bootstrap_rows.append(
            {
                "Metric": label,
                "Mean improvement": result["observed_mean_difference"],
                "95% CI lower": result["ci_95_lower"],
                "95% CI upper": result["ci_95_upper"],
                "Probability positive": result["bootstrap_probability_positive"],
                "Users compared": result["users_compared"],
                "Resamples": result["bootstrap_iterations"],
            }
        )

    if bootstrap_rows:
        bootstrap_frame = pd.DataFrame(bootstrap_rows)
        display_bootstrap = bootstrap_frame.copy()
        for col in [
            "Mean improvement",
            "95% CI lower",
            "95% CI upper",
            "Probability positive",
        ]:
            display_bootstrap[col] = display_bootstrap[col].map(
                lambda value: "{:.4f} ({:.2%})".format(value, value)
                if col != "Probability positive"
                else "{:.2%}".format(value)
            )
        st.dataframe(
            display_bootstrap,
            use_container_width=True,
            hide_index=True,
        )

        # Visualize confidence intervals using lower/upper endpoints.
        ci_chart = bootstrap_frame.set_index("Metric")[
            ["95% CI lower", "95% CI upper"]
        ]
        st.markdown("#### Bootstrap confidence interval bounds")
        st.bar_chart(ci_chart, use_container_width=True)

        all_positive = all(
            row["95% CI lower"] > 0 for row in bootstrap_rows
        )
        if all_positive:
            st.success(
                "All five 95% confidence intervals are above zero in this evaluation."
            )
        else:
            st.warning(
                "At least one confidence interval includes or crosses zero."
            )
    else:
        st.warning("No bootstrap results were found in the evaluation JSON.")

    # Methodology and provenance.
    with st.expander("Evaluation methodology and integrity", expanded=False):
        st.markdown(
            """
- Model selection was completed using the validation set.
- Final evaluation used the held-out test set.
- Test interactions were not used for model tuning.
- Final model training data consists of training + validation interactions.
- The comparison baseline is item-item collaborative filtering.
- Statistical comparison uses paired user-level percentile bootstrap.
- These offline metrics do not establish live product or business impact.
            """
        )
        st.write(
            "Test set used for tuning:",
            evaluation.get("test_set_used_for_tuning"),
        )
        st.write(
            "Model selection completed on validation:",
            evaluation.get("model_selection_completed_on_validation"),
        )
        st.write("Evaluation dataset:", evaluation.get("evaluation_data"))
        st.write("Training dataset:", evaluation.get("training_data"))
        st.write("Artifacts:", ", ".join(evaluation.get("artifacts", [])))

    st.caption(
        "Evaluation execution time: {:.2f} seconds".format(
            evaluation.get("execution_time_seconds", 0)
        )
    )
    st.caption(
        "Final model: {} · Evaluation data: {}".format(
            evaluation["selected_model"],
            evaluation["evaluation_data"],
        )
    )


# ============================================================
# SIDEBAR AND ROUTING
# ============================================================

def render_sidebar():
    with st.sidebar:
        st.markdown("# 🎬 StreamSense")
        st.caption("RECOMMENDATION INTELLIGENCE PLATFORM")
        st.divider()

        page = st.radio(
            "Workspace",
            [
                "Discover",
                "My Profile",
                "Explore Catalogue",
                "Model Insights",
                "Product Analytics",
                "Experimentation",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("### Demo profile")
        user_id = int(
            st.number_input(
                "MovieLens user ID",
                min_value=1,
                max_value=999999,
                value=1,
                step=1,
                help="Known dataset users receive personalized recommendations.",
            )
        )
        st.caption(
            "Known users receive personalized recommendations; "
            "unknown IDs use popularity fallback."
        )

        st.divider()
        st.markdown("### Demo session")

        if not st.session_state.ss_session_ended:
            st.success("Session active")
            st.caption(
                "Session ID: {}…".format(
                    st.session_state.ss_session_id[:12]
                )
            )
            if st.button("End demo session", use_container_width=True):
                end_session(user_id)
                st.rerun()
        else:
            st.warning("Session ended")
            if st.button("Start a new demo session", use_container_width=True):
                start_new_session(user_id)
                st.rerun()

        st.divider()
        st.caption("StreamSense {} · Local development".format(APP_VERSION))

        if get_tmdb_key():
            st.caption("Movie artwork: TMDB connected")
        else:
            st.caption("Movie artwork: configure TMDB API key")

    return page, user_id


page, user_id = render_sidebar()

if not st.session_state.ss_session_ended:
    start_session(user_id)
else:
    st.warning(
        "This demo session has ended. Start a new session from the sidebar to continue."
    )

if page == "Discover":
    page_discover(user_id)

elif page == "My Profile":
    page_profile(user_id)

elif page == "Explore Catalogue":
    page_catalogue(user_id)

elif page == "Model Insights":
    page_insights()

elif page == "Product Analytics":
    render_hero(
        "Product analytics",
        "Understand discovery behaviour captured in this local demo.",
    )
    render_product_dashboard()

elif page == "Experimentation":
    render_hero(
        "Experimentation",
        "Compare recommendation strategies using the local demo experiment.",
    )
    render_experiment_dashboard()

render_footer()
