# movie_recommender_app.py
import os
import numpy as np
import pandas as pd
import streamlit as st
from difflib import get_close_matches
from io import BytesIO
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="MovieLens Hybrid Recommender", page_icon="🎬", layout="wide")

# -----------------------
# Config
# -----------------------
DATA_DIR = "ml-100k"
U_DATA = os.path.join(DATA_DIR, "u.data")
U_ITEM = os.path.join(DATA_DIR, "u.item")

GENRES = [
    "unknown", "Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery",
    "Romance", "Sci-Fi", "Thriller", "War", "Western"
]

# -----------------------
# Load data (cached)
# -----------------------
@st.cache_data(show_spinner=True)
def load_data():
    if not (os.path.exists(U_DATA) and os.path.exists(U_ITEM)):
        raise FileNotFoundError(
            f"Cannot find MovieLens files in '{DATA_DIR}'. Expected:\n- {U_DATA}\n- {U_ITEM}"
        )

    ratings = pd.read_csv(
        U_DATA, sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"],
        encoding="latin-1"
    )
    # u.item has many columns — read id, title, and 19 genre flags (cols 5..23 zero-indexed)
    movies = pd.read_csv(
        U_ITEM, sep="|", header=None, encoding="latin-1",
        usecols=[0, 1] + list(range(5, 24)),
        names=["movie_id", "title"] + [f"genre_{g}" for g in GENRES]
    )

    data = pd.merge(ratings, movies[["movie_id", "title"] + [f"genre_{g}" for g in GENRES]], on="movie_id")

    # user–item rating matrix
    user_movie = data.pivot_table(index="user_id", columns="title", values="rating")
    return data, ratings, movies, user_movie

data, ratings, movies, user_movie = load_data()
catalog_titles = list(user_movie.columns)

# -----------------------
# Precompute similarities (cached)
# -----------------------
@st.cache_data(show_spinner=True)
def build_similarity(user_movie_: pd.DataFrame):
    filled = user_movie_.fillna(0)

    # Item–item (movie) cosine similarity
    movie_sim = cosine_similarity(filled.T)
    movie_sim_df = pd.DataFrame(movie_sim, index=user_movie_.columns, columns=user_movie_.columns)

    # User–user cosine similarity
    user_sim = cosine_similarity(filled)
    user_sim_df = pd.DataFrame(user_sim, index=user_movie_.index, columns=user_movie_.index)

    return movie_sim_df, user_sim_df

movie_sim_df, user_sim_df = build_similarity(user_movie)

# -----------------------
# Helpers
# -----------------------
def fuzzy_find_movie(query: str) -> str | None:
    """Partial include first, then fuzzy string match (case-insensitive)."""
    if not query:
        return None
    q = query.strip().lower()
    # partial
    partial = [t for t in catalog_titles if q in t.lower()]
    if partial:
        return partial[0]
    # fuzzy fallback
    lowers = [t.lower() for t in catalog_titles]
    match = get_close_matches(q, lowers, n=1, cutoff=0.3)
    if match:
        return catalog_titles[lowers.index(match[0])]
    return None

def map_to_titles(raw_list: list[str]) -> tuple[list[str], list[str]]:
    matched, skipped = [], []
    seen = set()
    for q in raw_list:
        t = fuzzy_find_movie(q)
        if t:
            if t not in seen:
                matched.append(t); seen.add(t)
        else:
            skipped.append(q)
    return matched, skipped

def item_based_scores(anchor_title: str) -> pd.Series:
    """
    Return a similarity score (0..1-ish) for all movies vs the anchor_title
    using precomputed cosine similarity.
    """
    if anchor_title not in movie_sim_df.index:
        return pd.Series(dtype=float)
    sims = movie_sim_df[anchor_title].copy()
    # Drop self
    sims = sims.drop(index=anchor_title, errors="ignore")
    return sims

def item_based_multi_scores(liked_titles: list[str]) -> pd.Series:
    if not liked_titles:
        return pd.Series(0.0, index=user_movie.columns)
    s = pd.Series(0.0, index=user_movie.columns)
    for t in liked_titles:
        if t in movie_sim_df.index:
            s = s.add(movie_sim_df[t], fill_value=0.0)
    s = s / max(len(liked_titles), 1)
    # drop any exact liked titles
    return s.drop(labels=[t for t in liked_titles if t in s.index], errors="ignore")

def user_based_scores(user_id: int, top_k: int = 40) -> pd.Series:
    """
    Predict scores for movies using top-k similar users:
      score(m) = weighted average of neighbors' ratings on m (cosine weights)
    """
    if user_id not in user_movie.index:
        return pd.Series(0.0, index=user_movie.columns)

    # similarities to this user
    sims = user_sim_df.loc[user_id].drop(index=user_id, errors="ignore")
    sims = sims.sort_values(ascending=False)
    neighbors = sims.head(top_k)

    # neighbor ratings matrix
    nbr_ratings = user_movie.loc[neighbors.index]

    # weighted sum (ignore NaNs)
    weights = neighbors.values.reshape(-1, 1)  # column vector
    weighted = np.nan_to_num(nbr_ratings.values) * weights
    denom = ( (~nbr_ratings.isna()).values * weights ).sum(axis=0)

    numer = weighted.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        preds = np.divide(numer, denom, out=np.zeros_like(numer, dtype=float), where=denom>0)

    scores = pd.Series(preds, index=user_movie.columns)

    # remove movies already seen by the user
    seen = user_movie.loc[user_id].dropna().index
    scores = scores.drop(index=seen, errors="ignore")

    return scores

def minmax(series: pd.Series) -> pd.Series:
    s = series.dropna()
    if s.empty or s.min() == s.max():
        return series.fillna(0.0) * 0.0
    return (series - s.min()) / (s.max() - s.min())

def filter_by_genres(df_scores: pd.Series, selected_genres: list[str]) -> pd.Series:
    if not selected_genres:
        return df_scores
    # Build a boolean mask from movie genre flags
    m = movies.set_index("title")
    mask = pd.Series(False, index=df_scores.index)
    for g in selected_genres:
        col = f"genre_{g}"
        valid = m.loc[df_scores.index, col] == 1
        mask = mask | valid
    return df_scores[mask]

def to_download_csv(df: pd.DataFrame) -> BytesIO:
    buf = BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return buf

# -----------------------
# UI
# -----------------------
st.title("🎬 MovieLens 100K — Hybrid Recommender")
st.caption("Content-based (item) + Collaborative (user) — fuzzy search, genres, CSV export")

with st.sidebar:
    st.header("⚙️ Settings")
    n_recs = st.slider("Number of recommendations", 5, 50, 15, 1)
    use_item_only = st.checkbox("Item-based CF only (faster)")

    st.markdown("**Weights (for Hybrid mode)** — normalized to sum to 1")
    w_item = st.number_input("Movie similarity weight", 0.0, 1.0, 0.6, 0.05)
    w_user = st.number_input("User similarity weight", 0.0, 1.0, 0.4, 0.05)

    st.divider()
    st.markdown("**Personalization (optional)**")
    user_id_str = st.text_input("User ID (1–943)")
    user_id_val = None
    if user_id_str.strip():
        try:
            uid = int(user_id_str)
            if uid in user_movie.index:
                user_id_val = uid
            else:
                st.warning(f"User {uid} not found. User signal will be 0.", icon="⚠️")
        except ValueError:
            st.warning("User ID must be a number. User signal will be 0.", icon="⚠️")

st.subheader("🧠 Pick movies you like")
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    liked_from_catalog = st.multiselect(
        "Pick from catalog (searchable):", options=catalog_titles, placeholder="Type to search…"
    )

with col2:
    typed = st.text_input("…or type titles (comma-separated, partial OK)", placeholder="e.g., titanic, star wars")
    typed_list = [s.strip() for s in typed.split(",") if s.strip()]
    matched, skipped = map_to_titles(typed_list)
    if skipped:
        st.warning(f"Couldn't match: {', '.join(skipped)}", icon="⚠️")

# Merge liked lists (preserve order, dedup)
liked_all = []
for t in liked_from_catalog + matched:
    if t not in liked_all:
        liked_all.append(t)

st.write("**Liked movies (resolved):**", ", ".join(liked_all) if liked_all else "—")

st.subheader("🎭 Filter by Genre")
genre_choices = st.multiselect("Choose genres (optional):", options=GENRES, default=[])

go = st.button("🔎 Get Recommendations")

# -----------------------
# Recommender Logic
# -----------------------
if go:
    with st.spinner("Computing recommendations…"):
        if use_item_only:
            # Item-only path: average item similarities for liked titles
            item_scores = item_based_multi_scores(liked_all)
            scores = item_scores.copy()
            # Genre filter
            scores = filter_by_genres(scores, genre_choices)
            top = scores.sort_values(ascending=False).head(n_recs)
            result = pd.DataFrame({"title": top.index, "score": top.values})
        else:
            # Hybrid path: combine normalized item + user signals with weights
            item_scores = item_based_multi_scores(liked_all)
            user_scores = user_based_scores(user_id_val, top_k=40) if user_id_val else pd.Series(0.0, index=user_movie.columns)

            # Normalize both to 0..1 then combine
            item_n = minmax(item_scores).reindex(user_movie.columns).fillna(0.0)
            user_n = minmax(user_scores).reindex(user_movie.columns).fillna(0.0)

            total = w_item + w_user
            if total <= 0:
                w_item, w_user = 1.0, 0.0
                total = 1.0
            w_item_n = w_item / total
            w_user_n = w_user / total

            hybrid = w_item_n * item_n + w_user_n * user_n

            # If user provided, drop seen movies
            if user_id_val:
                seen = user_movie.loc[user_id_val].dropna().index
                hybrid = hybrid.drop(index=seen, errors="ignore")

            # Genre filter
            hybrid = filter_by_genres(hybrid, genre_choices)

            top = hybrid.sort_values(ascending=False).head(n_recs)
            result = pd.DataFrame({"title": top.index, "score": top.values})

    if result.empty:
        st.warning("No recommendations found. Try different inputs.", icon="⚠️")
    else:
        st.subheader("✅ Top Recommendations")
        st.dataframe(result, use_container_width=True)

        # CSV download
        csv_buf = BytesIO()
        result.to_csv(csv_buf, index=False)
        csv_buf.seek(0)
        st.download_button(
            "⬇️ Download CSV",
            data=csv_buf,
            file_name="recommendations.csv",
            mime="text/csv"
        )

        # Extras: show nearest neighbors per liked title (item view)
        if liked_all:
            st.divider()
            st.subheader("🔗 Similar-to picks (item-based view)")
            tabs = st.tabs([f"Like: {t}" for t in liked_all[:5]])
            for tab, t in zip(tabs, liked_all[:5]):
                with tab:
                    sims = item_based_scores(t).sort_values(ascending=False).head(20)
                    st.dataframe(pd.DataFrame({"title": sims.index, "similarity": sims.values}))