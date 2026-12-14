import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from scipy.sparse import hstack

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="centered")

# Folder tempat app.py berada, supaya file tetap terbaca dari terminal mana pun
BASE_DIR = Path(__file__).parent


# ==============================
# Helpers
# ==============================
def remove_year_from_title(title: str) -> str:
    return re.sub(r"\(\d{4}\)", "", str(title)).strip()


# ==============================
# Load data & model
# ==============================
@st.cache_resource(show_spinner=True)
def load_data_and_model():
    needed = ["movies.csv", "ratings.csv", "titles_index.csv",
              "nn_model.pkl", "tfidf_title.pkl", "tfidf_genre.pkl"]
    missing = [f for f in needed if not (BASE_DIR / f).exists()]
    if missing:
        st.error(f"File belum ada di folder src: {', '.join(missing)}")
        st.stop()

    movies = pd.read_csv(BASE_DIR / "movies.csv")
    ratings = pd.read_csv(BASE_DIR / "ratings.csv")

    # Buang kolom yang tidak dipakai, movieId tetap disimpan
    df = pd.merge(movies, ratings, on="movieId")
    df = df.drop(columns=["timestamp", "userId", "rating"], errors="ignore")
    df = df.drop_duplicates(subset=["movieId"])

    # Preprocessing sama seperti saat training
    df["label"] = df["title"].str.strip()  # judul + tahun, untuk ditampilkan
    df["title"] = df["title"].apply(remove_year_from_title)
    df["genre"] = df["genres"].apply(lambda x: str(x).split("|"))
    df = df.drop(columns=["genres"])

    tfidf_title = joblib.load(BASE_DIR / "tfidf_title.pkl")
    tfidf_genre = joblib.load(BASE_DIR / "tfidf_genre.pkl")
    nn = joblib.load(BASE_DIR / "nn_model.pkl")

    # Samakan urutan baris dengan urutan saat training
    idx_map = pd.read_csv(BASE_DIR / "titles_index.csv")
    idx_map = idx_map.drop_duplicates(subset=["movieId"]).sort_values("training_index")
    df = idx_map[["movieId"]].merge(df, on="movieId", how="left", sort=False)

    X_title = tfidf_title.transform(df["title"])
    X_genre = tfidf_genre.transform(df["genre"].apply(lambda xs: " ".join(xs)))
    X = hstack([X_title, X_genre]).tocsr()

    # Sanity check jumlah baris
    if nn.n_samples_fit_ != X.shape[0]:
        st.error(f"Model dan data tidak cocok: model={nn.n_samples_fit_}, data={X.shape[0]}")
        st.stop()

    return df, X, nn


df, X, nn = load_data_and_model()


# ==============================
# Rekomendasi
# ==============================
def recommend_movies(idx: int, n: int):
    k = min(n + 50, X.shape[0])
    distances, indices = nn.kneighbors(X[idx], n_neighbors=k)

    recs, seen = [], {df["title"].iloc[idx]}
    for dist, i in zip(distances[0], indices[0]):
        title = df["title"].iloc[i]
        if i == idx or title in seen:
            continue
        recs.append((i, min(max(1.0 - float(dist), 0.0), 1.0)))  # cosine similarity
        seen.add(title)
        if len(recs) >= n:
            break
    return recs


# ==============================
# UI
# ==============================
st.title("🎬 Mau nonton apa malam ini?")
st.write(f"Pilih film yang kamu suka, lalu temukan yang mirip dari {len(df):,} film.")

choice = st.selectbox(
    "Film favoritmu",
    options=range(len(df)),
    format_func=lambda i: df["label"].iloc[i],
    index=None,
    placeholder="Ketik judul film",
)
n = st.slider("Jumlah rekomendasi", min_value=1, max_value=20, value=5)

if choice is None:
    st.info("Mulai dengan mengetik judul di kotak pencarian.")
else:
    recs = recommend_movies(choice, n)
    if not recs:
        st.warning("Tidak ada film mirip untuk judul ini. Coba judul lain.")
    for rank, (i, sim) in enumerate(recs, start=1):
        with st.container(border=True):
            st.markdown(f"**{rank}. {df['label'].iloc[i]}**")
            st.caption(", ".join(df["genre"].iloc[i]))
            st.progress(sim, text=f"Kemiripan {sim:.0%}")
