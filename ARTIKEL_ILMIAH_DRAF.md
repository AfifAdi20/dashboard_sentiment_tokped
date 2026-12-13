# Analisis Sentimen Ulasan Produk Tokopedia Menggunakan TF-IDF dan Random Forest untuk Mendukung Customer Intelligence

**Nama Penulis:** [Isi nama]  
**Program Studi:** [Isi program studi]  
**Institusi:** [Isi institusi]

## Abstrak

Ulasan pelanggan pada platform perdagangan elektronik memuat informasi mengenai pengalaman dan kepuasan konsumen yang dapat dimanfaatkan untuk mendukung pengambilan keputusan bisnis. Penelitian ini bertujuan membangun model klasifikasi sentimen terhadap ulasan produk Tokopedia menggunakan pembobotan Term Frequency–Inverse Document Frequency (TF-IDF) dan algoritma Random Forest. Dataset yang digunakan adalah Tokopedia Product Reviews 2025 dengan 65.543 baris dan 13 atribut. Variabel masukan model berupa teks ulasan (`review_text`), sedangkan target adalah label sentimen (`sentiment_label`) yang terdiri atas kelas positif, netral, dan negatif. Tahapan penelitian meliputi pemahaman data, eksplorasi, pembersihan teks, ekstraksi fitur TF-IDF, pembagian data stratified 80:20, pelatihan Random Forest, dan evaluasi. Pada eksperimen baseline yang dijalankan, model memperoleh accuracy 96,06%, macro F1-score 53,46%, dan weighted F1-score 96,59%. Perbedaan antara accuracy dan macro F1-score menunjukkan bahwa ketidakseimbangan kelas masih menjadi tantangan, terutama dalam mengenali ulasan netral dan negatif. Hasil ini menunjukkan bahwa model cukup baik untuk kelas mayoritas, tetapi belum memadai untuk menyimpulkan bahwa seluruh kelas sentimen telah dikenali secara seimbang. Informasi sentimen dapat menjadi masukan awal bagi penjual untuk memantau keluhan dan mengevaluasi kualitas produk maupun layanan.

**Kata kunci:** data mining, analisis sentimen, Tokopedia, TF-IDF, Random Forest, customer intelligence.

## 1. Pendahuluan

Pertumbuhan perdagangan elektronik membuat interaksi antara penjual dan pelanggan berlangsung melalui berbagai fitur digital, salah satunya ulasan produk. Ulasan berisi penilaian dan pengalaman pelanggan mengenai produk, pengemasan, serta pelayanan. Informasi tersebut berpotensi membantu penjual memahami kebutuhan dan masalah pelanggan. Namun, pembacaan ulasan dalam jumlah besar secara manual membutuhkan waktu dan berisiko membuat pola keluhan tertentu terlewat.

Data mining dapat digunakan untuk menemukan pola dari kumpulan data dan mengubahnya menjadi informasi pendukung keputusan. Salah satu penerapannya adalah analisis sentimen, yaitu proses mengidentifikasi kecenderungan opini dalam teks. Dalam penelitian ini, representasi teks dilakukan menggunakan TF-IDF dan klasifikasi dilakukan menggunakan Random Forest.

Penelitian berfokus pada pertanyaan: **Bagaimana penerapan TF-IDF dan Random Forest dalam mengklasifikasikan sentimen ulasan produk Tokopedia untuk menghasilkan informasi yang mendukung customer intelligence?** Tujuan penelitian adalah mengeksplorasi karakteristik ulasan, membangun model klasifikasi sentimen, mengevaluasi performanya, serta merumuskan implikasi bisnis berdasarkan hasil analisis.

## 2. Tinjauan Pustaka

### 2.1 Data Mining dan Customer Intelligence

Data mining merupakan proses menemukan pola atau pengetahuan yang berguna dari data. Dalam konteks customer intelligence, hasil analisis data pelanggan dapat digunakan untuk memahami opini, kebutuhan, dan pengalaman pelanggan sehingga organisasi memiliki dasar yang lebih terukur dalam menyusun strategi.

### 2.2 Analisis Sentimen

Analisis sentimen merupakan pendekatan pengolahan bahasa alami untuk mengidentifikasi polaritas opini dalam teks. Pada penelitian ini, kelas sentimen mengikuti label yang tersedia pada dataset, yaitu positif, netral, dan negatif.

### 2.3 TF-IDF

TF-IDF memberikan bobot pada istilah berdasarkan frekuensi kemunculannya dalam dokumen dan tingkat kelangkaannya pada seluruh kumpulan dokumen. Representasi ini mengubah teks menjadi vektor numerik yang dapat digunakan oleh algoritma pembelajaran mesin.

### 2.4 Random Forest

Random Forest merupakan algoritma ensemble yang membangun sejumlah decision tree dan menggabungkan hasil prediksinya. Pada penelitian ini digunakan untuk memprediksi kelas sentimen berdasarkan fitur TF-IDF.

## 3. Metodologi Penelitian

Penelitian mengikuti alur CRISP-DM secara operasional, yaitu business understanding, data understanding, data preparation, modeling, evaluation, dan deployment berupa dashboard prototipe.

### 3.1 Dataset

Dataset Tokopedia Product Reviews 2025 yang digunakan berisi 65.543 ulasan dan 13 atribut. Data mencakup teks dan tanggal ulasan, identitas produk dan toko, kategori, harga, rating, jumlah terjual, serta label sentimen. Rentang tanggal ulasan pada file adalah 18 November 2015 sampai 12 Desember 2025. Terdapat 5.521 produk unik, 856 toko unik, dan enam kategori produk.

Distribusi label pada data adalah 63.943 positif (97,56%), 802 netral (1,22%), dan 798 negatif (1,22%). Kolom `product_variant` memiliki 38.794 nilai kosong, sedangkan kolom lainnya tidak memiliki nilai kosong. Tidak ditemukan baris duplikat berdasarkan pemeriksaan seluruh kolom.

### 3.2 Eksplorasi dan Persiapan Data

Eksplorasi dilakukan terhadap distribusi sentimen, rating, kategori produk, tanggal ulasan, dan panjang teks. Untuk pemodelan, teks ulasan diubah menjadi huruf kecil, URL serta karakter nonhuruf dihapus, spasi dirapikan, dan stopword tertentu dihapus. Kata negasi seperti “tidak”, “bukan”, dan “belum” dipertahankan karena dapat mengubah makna sentimen. Eksperimen baseline yang dilaporkan belum menggunakan stemming Sastrawi.

Kolom `rating` tidak digunakan sebagai fitur prediktor. Pada dataset ini, label sentimen berhubungan langsung dengan rating (rating 1–2 negatif, rating 3 netral, dan rating 4–5 positif). Memasukkan rating sebagai fitur akan menimbulkan target leakage dan membuat evaluasi tidak merepresentasikan prediksi sentimen dari teks ulasan.

### 3.3 Ekstraksi Fitur dan Pemodelan

Teks yang telah dibersihkan direpresentasikan menggunakan TfidfVectorizer dengan konfigurasi unigram dan bigram (`ngram_range=(1,2)`), `min_df=2`, `max_df=0.98`, `max_features=30000`, dan `sublinear_tf=True`. Data dibagi menjadi 80% data latih dan 20% data uji menggunakan stratifikasi label serta `random_state=42`.

Model Random Forest menggunakan 120 estimator, `max_features='sqrt'`, `min_samples_leaf=2`, `class_weight='balanced_subsample'`, dan `random_state=42`. Pembobotan kelas diterapkan untuk membantu model memperhatikan kelas minoritas.

### 3.4 Evaluasi

Evaluasi menggunakan accuracy, precision, recall, F1-score per kelas, macro F1-score, weighted F1-score, dan confusion matrix. Macro F1 menjadi perhatian utama karena menghitung rata-rata F1 antarkelas tanpa membiarkan kelas mayoritas mendominasi nilai evaluasi.

## 4. Hasil dan Pembahasan

### 4.1 Hasil Eksplorasi Data

Sebanyak 97,56% ulasan berlabel positif, sementara kelas netral dan negatif masing-masing hanya sekitar 1,22%. Rating 5 merupakan rating terbanyak (61.525 ulasan), disusul rating 4 sebanyak 2.418, rating 3 sebanyak 802, rating 1 sebanyak 547, dan rating 2 sebanyak 251. Kategori dengan jumlah ulasan terbanyak adalah Makanan & Minuman (17.859), diikuti Olahraga (15.600), Pertukangan (11.500), Kesehatan (8.959), Handphone & Tablet (7.423), dan Elektronik (4.202).

### 4.2 Hasil Klasifikasi

Pada eksperimen baseline dengan 13.067 data uji, model memperoleh accuracy 96,06%, macro F1-score 53,46%, dan weighted F1-score 96,59%. Rincian metrik per kelas ditampilkan pada Tabel 1.

| Kelas | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 35,68% | 47,80% | 40,86% | 159 |
| Neutral | 16,33% | 30,63% | 21,30% | 160 |
| Positive | 98,99% | 97,48% | 98,23% | 12.748 |

Confusion matrix dengan urutan kelas negatif, netral, positif adalah:

| Aktual / Prediksi | Negative | Neutral | Positive |
|---|---:|---:|---:|
| Negative | 76 | 30 | 53 |
| Neutral | 37 | 49 | 74 |
| Positive | 100 | 221 | 12.427 |

Model sangat baik mengenali kelas positif, tetapi performanya jauh lebih rendah pada kelas netral dan negatif. Nilai accuracy yang tinggi terutama dipengaruhi dominasi kelas positif. Macro F1-score memberikan gambaran lebih seimbang dan menunjukkan bahwa model masih perlu ditingkatkan sebelum digunakan sebagai sistem klasifikasi operasional.

### 4.3 Implikasi Bisnis

Hasil analisis sentimen dapat digunakan sebagai alat pemantauan awal. Penjual dapat meninjau kategori atau produk yang memiliki jumlah ulasan negatif lebih tinggi, membaca kembali teks ulasan yang terindikasi negatif, dan mengelompokkan tema keluhan seperti kualitas produk, kesesuaian deskripsi, pengemasan, atau pengiriman. Rekomendasi tindakan harus didasarkan pada pemeriksaan teks ulasan dan konteks produk, bukan hanya label prediksi model.

Dashboard prototipe disiapkan untuk menampilkan distribusi sentimen, rating, kategori, jumlah ulasan negatif, performa model, pencarian ulasan, dan prediksi teks baru. Karena recall kelas minoritas masih terbatas, dashboard perlu memberi catatan bahwa prediksi otomatis merupakan estimasi dan bukan penilaian pasti.

## 5. Kesimpulan dan Saran

Penelitian ini menerapkan TF-IDF dan Random Forest untuk mengklasifikasikan sentimen ulasan produk Tokopedia. Eksperimen baseline memperoleh accuracy 96,06%, tetapi macro F1-score hanya 53,46%. Model mampu mengenali ulasan positif dengan baik, namun masih kesulitan mengidentifikasi kelas negatif dan netral akibat ketidakseimbangan distribusi label. Dengan demikian, accuracy tidak cukup digunakan sebagai satu-satunya ukuran keberhasilan.

Penelitian selanjutnya disarankan membandingkan beberapa strategi penanganan ketidakseimbangan kelas, melakukan tuning parameter, menguji model pembanding seperti Logistic Regression atau Linear SVM, serta melakukan validasi manual terhadap sebagian label. Stemming bahasa Indonesia dapat diuji sebagai eksperimen tambahan dan hasilnya dibandingkan secara terukur. Analisis tema keluhan juga dapat dikembangkan agar rekomendasi bisnis lebih spesifik.

## Daftar Pustaka Awal

1. Breiman, L. (2001). Random Forests. *Machine Learning, 45*, 5–32. https://doi.org/10.1023/A:1010933404324
2. Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & Management, 24*(5), 513–523. https://doi.org/10.1016/0306-4573(88)90021-0
3. Chapman, P., Clinton, J., Kerber, R., Khabaza, T., Reinartz, T., Shearer, C., & Wirth, R. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS.
4. scikit-learn developers. (n.d.). *TfidfVectorizer documentation*. https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
5. scikit-learn developers. (n.d.). *RandomForestClassifier documentation*. https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
6. [Lengkapi sitasi halaman Kaggle dataset Tokopedia Product Reviews 2025 sesuai akun pengunggah dan URL dataset yang digunakan.]

---

**Catatan sebelum dikumpulkan:** Naskah ini adalah draf berbasis eksperimen baseline yang benar-benar dijalankan. Lengkapi identitas penulis, tambahkan sitasi ilmiah dari artikel/jurnal yang benar-benar dibaca, masukkan gambar EDA dan confusion matrix dari folder `reports/`, serta perbarui hasil dan pembahasan jika eksperimen optimasi menghasilkan model yang lebih baik. Jangan menyebut model baseline sebagai model terbaik tanpa perbandingan eksperimen yang memadai.
