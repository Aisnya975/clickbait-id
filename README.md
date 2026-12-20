# SaringBerita.ID — Deteksi Pola Clickbait & Hoax Berita Lokal Bengkulu

**SaringBerita.ID** adalah prototipe aplikasi web berbasis *Machine Learning* (Flask + Scikit-learn) yang berfungsi sebagai **alat bantu penyaringan awal** berbasis pola bahasa untuk mendeteksi indikasi **clickbait** dan **hoax** pada teks isu umum maupun judul berita lokal Bengkulu.

> **Catatan:** Sistem ini bukan pemeriksa kebenaran fakta lapangan secara mutlak. Hasil prediksi digunakan sebagai indikasi awal sebelum pembaca melakukan verifikasi ke sumber resmi.

- **Demo Live (PythonAnywhere):** https://aisnya.pythonanywhere.com
- **Repositori GitHub:** https://github.com/Aisnya975/clickbait-id

---

## Anggota Kelompok (Informatika — Universitas Bengkulu)
1. **Aisyah Azzahrah** — `G1A024033`
2. **Widya Rusti Pratiwi** — `G1A024059`
3. **Afifah Chairunnisya** — `G1A024082`

---

## Fitur Utama
- **Dua Mode Analisis:** Deteksi **Hoax** dan deteksi **Clickbait**.
- **Perbandingan Dua Model:** Mendukung **Logistic Regression (Utama)** dan **Multinomial Naive Bayes (Pembanding)** dengan representasi **TF-IDF (n-gram 1–2)**.
- **Keputusan Tiga-Status & Ambang Terkalibrasi:**
  - *Hoax* (`threshold = 0.65`) & *Clickbait* (`threshold = 0.55`).
  - Zona abu-abu **Perlu Verifikasi Lanjutan** (`label = 2`) untuk menekan *false positive* pada teks yang belum meyakinkan.
- **Penjelasan Prediksi Lokal:** Menampilkan skor indikasi (%), tingkat risiko, daftar kata/frasa dominan TF-IDF, rincian analisis teks, serta saran verifikasi.
- **Antarmuka Web Ber-tab:** Tema gelap responsif dengan tab **Deteksi**, **Panduan & Pola**, dan **Tentang & Batasan**.

---

## Ringkasan Dataset & Evaluasi Model
### Dataset
- **CLICK-ID (`community-datasets/id_clickbait`):** 15.000 baris awal, **14.966 baris bersih** (58,05% Informatif, 41,95% Clickbait), dibagi *stratified* 70/15/15.
- **Uji Lokal Bengkulu (`data/local_test/bengkulu_test_labeled.csv`):** Judul berita lokal Bengkulu berlabel manual untuk menguji generalisasi lintas domain.
- **Hoax (`data/raw/hoax_umpo.csv`):** Dataset klaim/tweet berbahasa Indonesia (mengalami ketimpangan kelas awal sehingga ditangani dengan pembersihan teks, penyesuaian *threshold*, dan kalibrasi probabilitas).

### Hasil Eksperimen Clickbait (`02_tfidf_baseline.ipynb`)
| Model | Macro-F1 (VAL) | Macro-F1 (TEST) | Macro-F1 (LOCAL TEST Bengkulu) |
| :--- | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression (Utama)** | **0,7519** | **0,7413** | **0,6754** |
| **TF-IDF + Multinomial Naive Bayes** | 0,7369 | 0,7220 | 0,6445 |

---

## Struktur Folder
```text
clickbait-id/
├── app/
│   ├── app.py                   # Server Flask & endpoint POST /api/predict
│   └── templates/
│       └── index.html           # Antarmuka web SaringBerita.ID
├── data/
│   ├── raw/                     # Dataset mentah (CLICK-ID / hoax_umpo)
│   └── local_test/              # Dataset uji lokal Bengkulu (bengkulu_test_labeled.csv)
├── models/
│   ├── hoax_tfidf_logreg.joblib
│   ├── hoax_tfidf_nb.joblib
│   ├── tfidf_logreg.joblib
│   └── tfidf_nb.joblib
├── notebooks/
│   ├── 01_eda.ipynb             # EDA & pembersihan data CLICK-ID
│   └── 02_tfidf_baseline.ipynb  # Training & evaluasi TF-IDF (LogReg & NB)
├── requirements.txt
└── README.md
