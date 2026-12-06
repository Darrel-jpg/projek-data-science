# PROMPT ANTIGRAVITY — SISTEM REKOMENDASI KOMODITAS PERTANIAN

Bertindaklah sebagai **Senior Data Scientist sekaligus Python Web Developer**. Bangun sebuah proyek Data Science end-to-end berupa website interaktif dan kode program untuk topik:

> **Pengembangan Sistem Rekomendasi Komoditas Pertanian Berdasarkan Karakteristik Tanah dan Kondisi Lingkungan Menggunakan Machine Learning**

## 1. Tujuan proyek

Buat aplikasi yang membantu pengguna memperoleh rekomendasi jenis komoditas/tanaman berdasarkan kondisi tanah dan lingkungan. Pengguna memasukkan nilai karakteristik lahan, kemudian model Machine Learning memprediksi komoditas yang paling sesuai menurut pola pada dataset.

Proyek ini merupakan **multiclass classification** karena target yang diprediksi adalah kategori/nama tanaman, bukan nilai numerik.

**Batasan pekerjaan:** kerjakan website aplikasi dan seluruh kode program yang diperlukan saja. **Jangan membuat PPT, slide presentasi, laporan akademik, artikel, atau dokumen laporan dalam format PDF/DOCX.** README singkat untuk petunjuk instalasi dan menjalankan aplikasi tetap boleh dibuat.

## 2. Struktur direktori dan dataset yang sudah tersedia

Direktori proyek yang sedang dibuka di Antigravity sudah memiliki folder `dataset` dengan satu file dataset di dalamnya. Dari tampilan Explorer, nama file terlihat terpotong sebagai `Crop_recommen...`; karena itu, periksa nama file yang sebenarnya langsung dari filesystem dan jangan menebak atau mengganti namanya.

Struktur awal yang terlihat:

```text
project-root/
└── dataset/
    └── Crop_recommen...   # periksa nama dan ekstensi file yang sebenarnya
```

Ketentuan pengelolaan dataset:

1. Gunakan dataset lokal yang sudah tersedia di folder `dataset`. Jangan mengunduh dataset pengganti atau membuat dataset sintetis.
2. Periksa file, ekstensi, ukuran, nama kolom, jumlah baris, tipe data, nilai kosong, duplikasi, distribusi target, dan rentang nilai sebelum mengembangkan model.
3. Identifikasi file CSV secara otomatis dari folder `dataset` atau gunakan nama file sebenarnya setelah memeriksanya. Jangan mengasumsikan nama file persis jika belum diverifikasi.
4. Jangan memindahkan, menghapus, atau menimpa dataset asli.
5. Jika struktur atau kolom dataset ternyata berbeda dari perkiraan, sesuaikan implementasi dengan data aktual dan jelaskan temuan tersebut di README. Jangan mengarang kolom atau nilai.

Dataset Crop Recommendation yang umum digunakan memiliki fitur seperti berikut. **Daftar ini hanya acuan awal; pastikan semuanya benar-benar tersedia pada file lokal sebelum digunakan.**

| Kolom yang mungkin tersedia | Makna |
|---|---|
| `N` | Kandungan nitrogen |
| `P` | Kandungan fosfor |
| `K` | Kandungan kalium |
| `temperature` | Suhu |
| `humidity` | Kelembapan |
| `ph` | Tingkat keasaman tanah |
| `rainfall` | Curah hujan |
| `label` | Nama tanaman/komoditas sebagai target |

Jangan mencantumkan satuan untuk N, P, atau K jika satuannya tidak dijelaskan oleh dataset. Untuk fitur lainnya, gunakan satuan hanya jika memang dapat dipastikan dari dokumentasi dataset atau konteks data. Di tampilan aplikasi, tampilkan nama fitur yang mudah dipahami dan jangan memberikan klaim agronomis yang tidak didukung data.

## 3. Teknologi yang digunakan

Gunakan stack berikut agar mudah dijalankan secara lokal:

- **Python** sebagai bahasa pemrograman.
- **Pandas dan NumPy** untuk pengolahan data.
- **Scikit-learn** untuk preprocessing, training, dan evaluasi Machine Learning.
- **Streamlit** untuk website/dashboard interaktif.
- **Plotly** atau Matplotlib untuk visualisasi.
- **Joblib** untuk menyimpan dan memuat model.

Gunakan versi library yang kompatibel satu sama lain dan cantumkan seluruh dependensi yang benar-benar digunakan di `requirements.txt`.

## 4. Alur Data Science yang wajib diimplementasikan

### A. Business Understanding

Masalah yang diangkat adalah kesulitan menentukan komoditas pertanian yang sesuai dengan karakteristik tanah dan kondisi lingkungan. Tujuan sistem adalah menyediakan rekomendasi awal berbasis data untuk membantu proses pemilihan komoditas.

Beri penjelasan singkat di halaman aplikasi mengenai:

- Masalah yang ingin dibantu oleh sistem.
- Tujuan sistem.
- Siapa calon pengguna sistem, misalnya petani atau pihak yang membantu perencanaan budidaya.
- Batasan bahwa hasil merupakan rekomendasi berdasarkan pola dataset, bukan jaminan hasil panen atau pengganti konsultasi ahli pertanian.

Jangan mengklaim aplikasi meningkatkan hasil panen atau keuntungan jika hal tersebut tidak diuji oleh dataset.

### B. Data Understanding

Buat fungsi eksplorasi data untuk menampilkan:

- Jumlah baris dan kolom.
- Nama dan tipe setiap kolom.
- Jumlah missing values per kolom.
- Jumlah baris duplikat.
- Statistik deskriptif fitur numerik.
- Distribusi jumlah data per kelas tanaman.
- Visualisasi distribusi fitur dan korelasi fitur numerik.

Gunakan data lokal yang sebenarnya. Visualisasi harus berasal dari dataset, bukan angka contoh yang dibuat-buat.

### C. Data Preparation

Implementasikan preprocessing secara benar dan terstruktur:

1. Pastikan kolom fitur dan target yang digunakan sesuai dengan dataset aktual.
2. Pisahkan fitur (`X`) dan target (`y`).
3. Periksa dan tangani missing values jika ditemukan. Pilih strategi yang sesuai dan dokumentasikan secara singkat.
4. Periksa duplikasi dan nilai tidak masuk akal. Jangan menghapus data secara otomatis tanpa alasan yang jelas.
5. Pastikan fitur yang dipakai model bertipe numerik dan target tersedia.
6. Bagi data menjadi data training dan testing, misalnya 80:20, dengan `stratify=y` dan `random_state` tetap jika jumlah data per kelas memungkinkan.
7. Hindari data leakage. Seluruh proses preprocessing yang mempelajari parameter dari data harus di-fit hanya pada training data melalui `Pipeline`.
8. Jangan memasukkan kolom target ke fitur input.

### D. Modeling

Bangun dan bandingkan minimal tiga model klasifikasi berikut, selama sesuai dengan karakteristik dataset:

1. Decision Tree Classifier.
2. Random Forest Classifier.
3. K-Nearest Neighbors (KNN).

Ketentuan:

- Gunakan `Pipeline` untuk preprocessing dan model.
- Untuk KNN, lakukan scaling menggunakan `StandardScaler` di dalam pipeline.
- Untuk model berbasis pohon, scaling tidak wajib.
- Tetapkan `random_state` pada model yang mendukungnya.
- Latih model hanya menggunakan training data.
- Bandingkan performa model pada test set yang sama.
- Simpan model terbaik menggunakan Joblib agar bisa digunakan oleh aplikasi tanpa melatih ulang pada setiap interaksi.
- Pilih model terbaik berdasarkan metrik yang masuk akal, terutama **macro F1-score** agar performa pada setiap kelas ikut diperhatikan. Tampilkan juga alasan pemilihan model.

Jangan menampilkan angka hasil akurasi atau skor sebelum model benar-benar dijalankan pada dataset lokal.

### E. Evaluation

Evaluasi setiap model menggunakan:

- Accuracy.
- Precision (macro).
- Recall (macro).
- F1-score (macro).
- Confusion matrix.
- Classification report per kelas.

Tampilkan perbandingan metrik dalam tabel dan grafik yang mudah dibaca. Tampilkan confusion matrix model terbaik. Jangan hanya mengandalkan accuracy.

Jika memungkinkan, tambahkan Stratified Cross Validation pada training set sebagai evaluasi pendukung. Jangan menggunakan test set untuk tuning model. Pastikan label pada confusion matrix terbaca dan urutannya konsisten.

### F. Deployment

Deploy model secara lokal melalui aplikasi Streamlit. Aplikasi harus memuat model tersimpan dan menyediakan formulir input kondisi lahan untuk menghasilkan prediksi.

## 5. Fitur website yang harus dibuat

Buat website dengan tampilan profesional, modern, bersih, responsif, dan mudah digunakan. Gunakan nuansa visual pertanian/teknologi dengan warna hijau sebagai aksen, latar yang nyaman dibaca, hierarki informasi yang jelas, serta visualisasi yang rapi. Hindari tampilan berlebihan, dekorasi yang tidak berguna, dan desain yang terkesan seperti template generik.

Gunakan bahasa Indonesia untuk antarmuka, judul, label, pesan validasi, dan penjelasan.

### Halaman 1 — Beranda

Tampilkan:

- Nama aplikasi dan judul proyek.
- Deskripsi singkat fungsi aplikasi.
- Ringkasan alur: input kondisi lahan → pemrosesan Machine Learning → rekomendasi komoditas.
- Ringkasan dataset aktual, seperti jumlah data dan jumlah jenis tanaman setelah berhasil dibaca.
- Ringkasan model terbaik beserta metrik evaluasinya setelah training selesai.
- Tombol/navigasi yang jelas menuju halaman rekomendasi.

### Halaman 2 — Rekomendasi Komoditas

Buat formulir untuk memasukkan seluruh fitur yang digunakan model dan benar-benar tersedia pada dataset lokal. Jika dataset memang berisi tujuh fitur yang umum, formulir meliputi:

- Nitrogen (N).
- Fosfor (P).
- Kalium (K).
- Suhu.
- Kelembapan.
- pH tanah.
- Curah hujan.

Ketentuan formulir:

1. Gunakan input numerik dengan label, keterangan, dan validasi yang jelas.
2. Rentang input harus mengacu pada rentang data training/dataset yang sebenarnya. Berikan peringatan ketika nilai input berada di luar rentang data, bukan diam-diam mengubahnya.
3. Sediakan tombol **“Prediksi Komoditas”**.
4. Tampilkan hasil prediksi utama dengan nama komoditas secara jelas.
5. Jika model mendukung `predict_proba`, tampilkan maksimal tiga kandidat teratas beserta skor modelnya. Beri label sebagai **skor/probabilitas prediksi model**, bukan kepastian bahwa tanaman akan tumbuh optimal.
6. Jika model tidak mendukung probabilitas, jangan membuat skor probabilitas palsu. Tampilkan hanya hasil prediksi utama atau gunakan metode pendukung yang dijelaskan dengan benar.
7. Berikan penjelasan bahwa hasil bergantung pada kualitas, cakupan, dan pola dataset.
8. Sediakan tombol untuk mengosongkan/reset formulir.
9. Jangan mengisi nilai input default seolah-olah itu rekomendasi nyata. Bila perlu, berikan contoh input yang jelas diberi label sebagai contoh.

### Halaman 3 — Eksplorasi Dataset

Tampilkan:

- Preview beberapa baris pertama dataset.
- Ringkasan ukuran dataset.
- Informasi fitur dan target.
- Missing values dan duplikasi.
- Statistik deskriptif.
- Distribusi masing-masing kelas tanaman.
- Grafik eksplorasi fitur yang relevan.

Gunakan nama tanaman aktual yang ditemukan di target dataset.

### Halaman 4 — Evaluasi Model

Tampilkan:

- Tabel perbandingan model dan metrik.
- Grafik perbandingan Accuracy dan Macro F1-score.
- Confusion matrix model terbaik.
- Classification report.
- Penjelasan singkat mengapa model terbaik dipilih.
- Feature importance untuk model terbaik jika memang didukung model yang dipilih. Jika tidak didukung, gunakan permutation importance atau jangan tampilkan bagian tersebut.

Jelaskan bahwa feature importance menunjukkan kontribusi relatif terhadap prediksi model dan bukan bukti hubungan sebab-akibat.

### Halaman 5 — Tentang Sistem

Tampilkan ringkasan tujuan, teknologi, sumber dataset jika informasinya tersedia, tahapan sistem, dan batasan penggunaan. Jangan mengarang identitas pembuat, institusi, sumber dataset, atau informasi yang tidak tersedia.

## 6. Struktur kode yang diharapkan

Buat struktur proyek yang rapi. Silakan sesuaikan jika diperlukan, tetapi pisahkan kode aplikasi, pengolahan data, training, dan visualisasi.

Contoh struktur:

```text
project-root/
├── app.py
├── dataset/
│   └── Crop_recommendation.csv   # gunakan nama file lokal yang benar
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── recommender.py
│   └── visualizations.py
├── models/
│   └── best_model.joblib         # dibuat oleh proses training
├── requirements.txt
├── README.md
└── .gitignore
```

Jangan membuat salinan dataset tanpa kebutuhan. Pastikan aplikasi bisa menemukan dataset dan model berdasarkan path relatif terhadap root proyek, bukan path absolut komputer tertentu.

## 7. Kualitas kode dan keandalan

- Gunakan fungsi dan modul yang terpisah serta nama variabel yang jelas.
- Tambahkan type hints pada fungsi penting jika sesuai.
- Tangani error ketika dataset tidak ditemukan, kolom wajib tidak ada, tipe data salah, atau model belum tersedia.
- Tampilkan pesan error yang mudah dipahami pengguna, bukan traceback mentah pada halaman website.
- Jangan menyembunyikan error saat training atau prediksi.
- Pastikan proses training dapat dijalankan ulang secara konsisten.
- Pisahkan proses training dari proses prediksi aplikasi.
- Gunakan path yang portabel (`pathlib`).
- Tambahkan `.gitignore` untuk virtual environment, cache Python, file editor, dan artefak sementara.
- Pastikan tidak ada ketergantungan pada API berbayar atau layanan eksternal.
- Jangan membuat fitur login, database, atau backend terpisah karena tidak dibutuhkan untuk ruang lingkup ini.

## 8. README dan cara menjalankan

Buat `README.md` singkat yang hanya berisi dokumentasi teknis proyek, meliputi:

- Deskripsi aplikasi.
- Struktur direktori.
- Persyaratan Python.
- Cara membuat dan mengaktifkan virtual environment.
- Cara memasang dependensi.
- Cara menjalankan training model.
- Cara menjalankan website Streamlit.

Pastikan instruksi sesuai dengan file dan perintah yang benar-benar dibuat. Contoh perintah Windows PowerShell dapat disertakan.

## 9. Langkah pengerjaan yang harus diikuti

Kerjakan secara berurutan:

1. **Inspeksi proyek:** lihat struktur direktori dan identifikasi nama file dataset yang sebenarnya.
2. **Inspeksi data:** baca dataset, periksa kolom, ukuran, kualitas, distribusi target, dan rentang fitur.
3. **Rancang implementasi:** tetapkan fitur dan target berdasarkan data aktual.
4. **Implementasi Data Science:** buat preprocessing, training, perbandingan model, evaluasi, dan penyimpanan model.
5. **Implementasi website:** buat seluruh halaman dan alur input-prediksi.
6. **Uji aplikasi:** jalankan proses training dan aplikasi, lalu perbaiki error yang ditemukan.
7. **Verifikasi akhir:** pastikan prediksi berasal dari model yang benar-benar dilatih menggunakan dataset lokal dan semua visualisasi berasal dari hasil pengolahan data aktual.

Jangan berhenti setelah membuat mockup atau tampilan statis. Website harus benar-benar terhubung dengan pipeline Machine Learning dan bisa digunakan.

## 10. Kriteria hasil akhir

Proyek dinyatakan selesai apabila:

- Dataset lokal berhasil dibaca tanpa mengubah file aslinya.
- Fitur dan target ditentukan berdasarkan kolom dataset aktual.
- Minimal tiga algoritma klasifikasi berhasil dibandingkan, jika sesuai dengan dataset.
- Metrik evaluasi dihitung dari hasil pengujian nyata.
- Model terbaik tersimpan dan dapat dimuat kembali.
- Pengguna dapat mengisi kondisi tanah/lingkungan dan memperoleh hasil prediksi.
- Halaman eksplorasi data dan evaluasi menampilkan informasi aktual.
- Aplikasi dapat dijalankan secara lokal mengikuti README.
- Tidak ada PPT, slide, laporan akademik, artikel, PDF, atau DOCX yang dibuat.

**Prioritas utama:** akurasi implementasi, kesesuaian dengan dataset lokal, alur Data Science yang benar, dan website yang berfungsi. Jangan mengorbankan validitas pengolahan data hanya demi tampilan visual.
