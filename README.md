# Tokopedia Product Reviews 2025 — Data Mining Project

Project klasifikasi sentimen untuk mendukung Customer Intelligence, menggunakan TF-IDF dan Random Forest serta dashboard Streamlit.

## Struktur folder

- `data/` — dataset CSV asli.
- `src/preprocessing.py` — preprocessing teks yang dipakai saat training dan prediksi.
- `src/eda.py` — EDA, ringkasan, tabel dan visualisasi.
- `src/train.py` — training TF-IDF + Random Forest dan evaluasi.
- `models/` — model hasil training.
- `reports/` — metrik, confusion matrix, feature importance, dan output EDA.
- `app.py` — dashboard Streamlit.

## Menjalankan di Visual Studio Code (Windows)

Buka terminal pada folder project, kemudian jalankan:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Jika PowerShell memblokir aktivasi environment:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

Letakkan dataset di `data/tokopedia_product_reviews_2025.csv` (sudah disertakan).

### 1. EDA

```powershell
python src/eda.py
```

Output disimpan ke `reports/`.

### 2. Training dan evaluasi

```powershell
python src/train.py
```

Training menyimpan `models/sentiment_model.joblib`, `reports/metrics.json`, confusion matrix, dan top TF-IDF features.

### 3. Jalankan dashboard

```powershell
streamlit run app.py
```

## Metode dan catatan metodologis

- Target: `sentiment_label`.
- Input model: `review_text` saja.
- `rating` sengaja tidak digunakan sebagai fitur karena label sentimen pada dataset berkaitan langsung dengan rating; menggunakannya dapat menyebabkan target leakage.
- Split: stratified 80:20, random_state 42.
- TF-IDF: unigram dan bigram, min_df=2, max_features=30.000, sublinear_tf=True, max_df=0.98.
- Random Forest: 120 trees, max_features=sqrt, min_samples_leaf=2, class_weight=balanced_subsample.
- Baseline yang sudah dieksekusi pada CSV yang disertakan menggunakan pembersihan teks, stopword removal sederhana, tanpa stemming. Untuk mengaktifkan stemming Sastrawi, ubah `USE_STEMMING = True` pada `src/train.py`, install requirements, lalu jalankan ulang training. Model dan dashboard harus selalu menggunakan konfigurasi preprocessing yang sama.

## Keterbatasan

Distribusi kelas sangat timpang (positive jauh lebih dominan). Karena itu, jangan menilai model dari accuracy saja. Laporkan precision, recall, F1 per kelas, macro F1, dan confusion matrix. Hindari klaim bahwa model sudah optimal hanya berdasarkan baseline.
