# Dashboard Segmentasi Pelanggan Mall (Streamlit)

Final Project Data Mining dan Visualisasi — Dataset no. 11: Mall Customer Segmentation Data.
Metode: K-Means, Hierarchical Clustering (Ward) dan Gaussian Mixture Model.

## Isi folder
| File | Fungsi |
|---|---|
| `app.py` | Aplikasi Streamlit (dashboard) |
| `data/Mall_Customers.csv` | Dataset asli (200 pelanggan) |
| `requirements.txt` | Library yang dibutuhkan saat deploy |
| `.streamlit/config.toml` | Tema tampilan |
| `Mall_Customers_Clean.xlsx` | Dataset bersih (format Excel, untuk dikumpulkan) |
| `FP_DMV_Mall_Customer_Segmentation.ipynb` | Syntax + output analisis (untuk dikumpulkan) |

## Menjalankan di laptop
```bash
pip install -r requirements.txt
streamlit run app.py
```
Lalu buka http://localhost:8501

## Deploy ke Streamlit Community Cloud (gratis)
1. Buat repository **public** di GitHub, misalnya `fp-dmv-mall-customer`.
2. Upload seluruh isi folder ini (termasuk folder `data/` dan `.streamlit/`).
   Folder `.streamlit` diawali titik; kalau tidak terlihat saat upload lewat browser,
   seret folder tersebut langsung atau upload dengan GitHub Desktop.
3. Buka https://share.streamlit.io → login dengan akun GitHub → **Create app** →
   **Deploy a public app from GitHub**.
4. Isi: Repository = repo tadi, Branch = `main`, Main file path = `app.py`.
   (Opsional) di *Advanced settings* pilih Python 3.11 atau 3.12.
5. Klik **Deploy** dan tunggu 2-5 menit. Link aplikasi (`https://....streamlit.app`) inilah yang
   dicantumkan di paper dan dikumpulkan.

## Struktur halaman dashboard (mengikuti tahapan panduan)
1. Latar Belakang — masalah, solusi, tujuan, deskripsi data
2. Preprocessing — cek missing/duplikat, outlier IQR, encoding, standardisasi, download data bersih
3. Statistik & Visualisasi — statistik deskriptif, histogram, violin, scatter, korelasi (dengan filter)
4. Feature Selection — uji t gender, statistik Hopkins, perbandingan kombinasi fitur, PCA
5. Pemodelan — Elbow, Silhouette, DBI, CH, BIC; hasil cluster, dendrogram, silhouette plot, profil
6. Evaluasi — perbandingan 3 metode, Adjusted Rand Index, profil & rekomendasi strategi
7. Prediksi — prediksi segmen pelanggan baru (satuan & upload CSV)
8. Kesimpulan
