# 🎬 Movie Recommender

Aplikasi web rekomendasi film berbasis konten, dibuat dengan Streamlit.
Proyek praktikum Machine Learning, Modul 6 (Web Model Deployment).

## Fitur
- Pencarian judul langsung dari daftar film
- 1 sampai 20 rekomendasi beserta genre dan tingkat kemiripan

## Cara kerja
Judul dan genre diubah menjadi vektor TF-IDF, digabung, lalu film terdekat dicari
dengan Nearest Neighbors. Model sudah dilatih sebelumnya, aplikasi hanya memuatnya.

## Menjalankan
Siapkan file berikut di folder `src` (tidak disertakan di repo):
`movies.csv`, `ratings.csv`, `titles_index.csv`, `nn_model.pkl`, `tfidf_title.pkl`, `tfidf_genre.pkl`

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run src/app.py

Di macOS/Linux, aktifkan dengan `source .venv/bin/activate`.
