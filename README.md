# Sistem Rekomendasi Komoditas Pertanian

Aplikasi web interaktif berbasis **Streamlit** dan **Scikit-learn** untuk merekomendasikan jenis komoditas tanaman (klasifikasi *multiclass*) berdasarkan karakteristik tanah dan kondisi lingkungan menggunakan dataset lokal.

## Deskripsi Aplikasi

Sistem ini membantu memberikan rekomendasi awal jenis komoditas pertanian dari input fitur lahan dan lingkungan (`N`, `P`, `K`, `temperature`, `humidity`, `ph`, dan `rainfall`). Seluruh eksplorasi data, pelatihan model, dan evaluasi performa dihitung langsung dari dataset lokal `dataset/Crop_recommendation.csv` (2.200 baris, 22 kelas komoditas, tanpa *missing values* maupun duplikasi baris).

Catatan penting:
- Kolom `N`, `P`, dan `K` ditampilkan tanpa satuan karena satuan unsur hara tersebut tidak tercantum di dalam file CSV lokal.
- Hasil prediksi merefleksikan pola pada dataset latih, bukan jaminan hasil panen atau pengganti konsultasi ahli pertanian.

## Struktur Direktori

```text
projek data science/
├── app.py                        # Aplikasi web Streamlit satu halaman (Rekomendasi Komoditas)
├── dataset/
│   └── Crop_recommendation.csv   # Dataset lokal (tidak dimodifikasi)
├── models/
│   ├── best_model.joblib         # Pipeline model terbaik tersimpan (dibuat saat training)
│   └── evaluation_results.json   # Metrik evaluasi, confusion matrix, dan rentang fitur latih
├── src/
│   ├── __init__.py
│   ├── config.py                 # Path relatif, metadata fitur, label antarmuka
│   ├── data_loader.py            # Deteksi CSV otomatis, pemuatan, dan ringkasan EDA
│   ├── preprocessing.py          # Audit kualitas data, train-test split, dan Pipeline ML
│   ├── train_model.py            # Training komparatif (Decision Tree, Random Forest, KNN)
│   ├── recommender.py            # Pemuatan model, validasi rentang input, dan prediksi
│   └── visualizations.py         # Grafik Plotly untuk EDA dan evaluasi model
├── tests/
│   └── test_pipeline.py          # Pengujian otomatis alur data, model, dan UI Streamlit
├── .streamlit/
│   └── config.toml               # Tema antarmuka Streamlit
├── requirements.txt
├── README.md
└── .gitignore
```

## Persyaratan Python

- Python **3.10** atau lebih baru (diuji pada Python **3.14.2**).

## Instalasi dan Persiapan Lingkungan (Windows PowerShell)

1. Buka folder proyek di terminal PowerShell, lalu buat dan aktifkan *virtual environment*:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> Jika eksekusi skrip PowerShell dibatasi oleh kebijakan lokal, jalankan terlebih dahulu:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

2. Pasang seluruh dependensi proyek:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Cara Menjalankan Training Model

Jalankan skrip training sebelum membuka aplikasi (atau setiap kali ingin melatih ulang dan memperbarui artefak di folder `models/`):

```powershell
python -m src.train_model
```

Perintah tersebut akan membandingkan **Decision Tree**, **Random Forest**, dan **K-Nearest Neighbors (KNN)** menggunakan `Pipeline` dan *Stratified Cross Validation* pada data latih, mengevaluasi pada test set (`80:20` terstratifikasi), lalu menyimpan model terbaik ke `models/best_model.joblib` beserta ringkasan evaluasinya ke `models/evaluation_results.json`.

## Cara Menjalankan Website Streamlit

Setelah proses training selesai, jalankan website secara lokal:

```powershell
python -m streamlit run app.py
```

Aplikasi akan terbuka pada alamat lokal yang ditampilkan di terminal (umumnya `http://localhost:8501`).

## Menjalankan Pengujian Otomatis

Untuk memverifikasi alur pemuatan dataset, preprocessing, prediksi model, dan halaman Streamlit (opsional, membutuhkan `pytest`):

```powershell
python -m pytest -v
```
