
import re
import json
import urllib.error
import urllib.request
import urllib.parse
from pathlib import Path

import streamlit as st


# ============================================================
# STREAMSENSE 2.0 — POSTER FIXED LAUNCHER
# Python 3.8 / Streamlit 1.39 compatible
#
# Keeps the existing application intact.
# Replaces only the poster lookup implementation at runtime.
# ============================================================

APP_FILE = Path(__file__).resolve().with_name("streamlit_app.py")

if not APP_FILE.exists():
    st.error("Could not find the original streamlit_app.py file.")
    st.stop()


POSTER_SECTION = r'''
# ============================================================
# POSTER LOOKUP — IMPROVED TMDB IMPLEMENTATION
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


def get_tmdb_title_candidates(title):
    """
    Generate search variants for MovieLens-style movie titles.

    Examples:
    Godfather, The -> The Godfather
    Usual Suspects, The -> The Usual Suspects
    Seven Samurai (alternate titles) -> Seven Samurai
    """

    clean = re.sub(r"\s*\(\d{4}\)\s*$", "", str(title)).strip()

    # Remove trailing alternate-title parentheses.
    # Preserve the primary title.
    clean = re.sub(r"\s*\([^()]*\)\s*$", "", clean).strip()

    candidates = [clean]

    # Convert MovieLens inverted articles.
    match = re.match(
        r"^(.*),\s*(The|A|An)$",
        clean,
        flags=re.IGNORECASE,
    )

    if match:
        candidates.append(
            "{} {}".format(match.group(2), match.group(1)).strip()
        )

    # Also try the title without punctuation.
    candidates.append(
        re.sub(r"[,.:;!?]", "", clean).strip()
    )

    # Remove duplicates while preserving order.
    unique = []
    seen = set()

    for candidate in candidates:
        key = normalize_movie_title(candidate)

        if key and key not in seen:
            seen.add(key)
            unique.append(candidate)

    return unique


@st.cache_data(ttl=86400, show_spinner=False)
def _lookup_tmdb_poster(title, year, api_key):
    if not api_key:
        return None

    candidates = get_tmdb_title_candidates(title)

    try:
        for query_title in candidates:
            params = urllib.parse.urlencode({
                "api_key": api_key,
                "query": query_title,
                "include_adult": "false",
                "year": year if year else "",
            })

            url = (
                "https://api.themoviedb.org/3/search/movie?"
                + params
            )

            request = urllib.request.Request(
                url,
                headers={"User-Agent": "StreamSense/2.1"},
            )

            with urllib.request.urlopen(request, timeout=12) as response:
                payload = json.loads(
                    response.read().decode("utf-8")
                )

            results = payload.get("results", [])

            if not results:
                continue

            target = normalize_movie_title(query_title)

            best_result = None
            best_score = -1

            for result in results:
                result_title = normalize_movie_title(
                    result.get("title", "")
                )

                original_title = normalize_movie_title(
                    result.get("original_title", "")
                )

                release_date = result.get("release_date", "")

                result_year = None

                if (
                    len(release_date) >= 4
                    and release_date[:4].isdigit()
                ):
                    result_year = int(release_date[:4])

                score = 0

                if result_title == target:
                    score += 100

                if original_title == target:
                    score += 90

                if year and result_year == year:
                    score += 80

                if result.get("poster_path"):
                    score += 30

                if result.get("release_date"):
                    score += 5

                if score > best_score:
                    best_score = score
                    best_result = result

            if best_result and best_result.get("poster_path"):
                return (
                    "https://image.tmdb.org/t/p/w500"
                    + best_result["poster_path"]
                )

    except urllib.error.HTTPError as error:
        print("TMDB HTTP error:", error.code, error.reason)

    except urllib.error.URLError as error:
        print("TMDB connection error:", error.reason)

    except Exception as error:
        print("TMDB poster lookup error:", repr(error))

    return None


@st.cache_data(ttl=86400, show_spinner=False)
def _download_tmdb_poster(poster_url):
    """
    Download and cache the actual image bytes.
    Streamlit displays these bytes instead of fetching the URL itself.
    """

    if not poster_url:
        return None

    try:
        request = urllib.request.Request(
            poster_url,
            headers={
                "User-Agent": "Mozilla/5.0 StreamSense/2.1",
            },
        )

        with urllib.request.urlopen(request, timeout=15) as response:
            image_bytes = response.read()

        if not image_bytes:
            return None

        return image_bytes

    except Exception as error:
        print("TMDB image download error:", repr(error))
        return None


def get_movie_poster(title):
    api_key = get_tmdb_key()

    if not api_key:
        return None

    year = extract_movie_year(title)

    clean_title = re.sub(
        r"\s*\(\d{4}\)\s*$",
        "",
        str(title),
    ).strip()

    return _lookup_tmdb_poster(
        clean_title,
        year,
        api_key,
    )


def poster_fallback(title, genres="", height=260):
    safe_title = html.escape(str(title))
    safe_genres = html.escape(str(genres)[:70])

    st.markdown(
        f"""
        <div class="poster-fallback" style="height:{height}px;">
            <div class="poster-mark">🎬</div>
            <div>
                <div class="poster-title">{safe_title}</div>
                <div class="poster-genre">{safe_genres}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_poster(title, genres="", height=260):
    poster_url = get_movie_poster(str(title))

    if poster_url:
        image_bytes = _download_tmdb_poster(poster_url)

        if image_bytes:
            try:
                st.image(
                    image_bytes,
                    use_container_width=True,
                )
                return

            except Exception as error:
                print(
                    "TMDB image display error:",
                    repr(error),
                )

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

        return "\u2605 {:.2f} / 5 \u00b7 {:,} ratings".format(
            float(rating),
            count,
        )

    except (TypeError, ValueError):
        return "Rating unavailable"


'''


# ============================================================
# LOAD ORIGINAL APPLICATION AND REPLACE POSTER SECTION
# ============================================================

with open(APP_FILE, "r", encoding="utf-8") as file:
    source = file.read()


start_marker = "# POSTER LOOKUP"
end_marker = "# SHARED PRESENTATION COMPONENTS"

start_index = source.find(start_marker)
end_index = source.find(end_marker, start_index)


if start_index == -1 or end_index == -1:
    st.error(
        "Could not locate the poster section in streamlit_app.py. "
        "The original application has not been modified."
    )
    st.stop()


source = (
    source[:start_index]
    + POSTER_SECTION
    + "\n\n# ============================================================\n"
    + end_marker
    + source[end_index + len(end_marker):]
)


# Execute the original application with the updated poster functions.
# Keep __file__ pointing to the original app so ROOT and SRC resolve correctly.

app_globals = {
    "__name__": "__main__",
    "__file__": str(APP_FILE),
    "__package__": None,
}

exec(
    compile(
        source,
        str(APP_FILE),
        "exec",
    ),
    app_globals,
)
