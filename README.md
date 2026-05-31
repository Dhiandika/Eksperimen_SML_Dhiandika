# Eksperimen SML - Dhiandika

Repository ini didekasikan untuk memenuhi **Kriteria 1 (Tingkat Advance - 4 pts)** pada Proyek Akhir kelas *Membangun Sistem Machine Learning* Dicoding.

## Profil Siswa
* **Nama**: I Putu Dhiandika Aditya Permana
* **Username Dicoding**: npemburu6

---

## Struktur Folder
```text
Eksperimen_SML_Dhiandika
├── .github/workflows/
│   └── preprocessing.yml          # GitHub Actions Preprocessing Workflow
├── namadataset_raw/
│   └── heart-disease.csv          # Raw Dataset (Heart Disease)
├── preprocessing/
│   ├── Eksperimen_Dhiandika.ipynb # Notebook Eksperimen & EDA
│   ├── automate_Dhiandika.py      # Automated Preprocessing Pipeline Script
│   └── namadataset_preprocessing/ # Hasil Preprocessing (siap latih)
│       ├── heart-disease_preprocessed.csv
│       ├── heart-disease_train.csv
│       └── heart-disease_test.csv
└── README.md                      # Dokumentasi Proyek
```

---

## Deskripsi Tahapan Preprocessing
Preprocessing otomatis pada file `automate_Dhiandika.py` mencakup langkah:
1. **Pembersihan Data**: Mendeteksi dan menghapus baris duplikat.
2. **Transformasi Fitur**: Melakukan standarisasi (StandardScaler) pada fitur numerik kontinu (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`).
3. **Data Splitting**: Memisahkan dataset secara stratifikasi (`stratify=y`) menjadi data latih (80%) dan data uji (20%) untuk menjaga keharmonisan kelas target.
4. **Penyimpanan**: Menyimpan dataset latih, uji, dan preprocessed lengkap dalam format CSV.

---

## Otomatisasi dengan GitHub Actions
Workflow CI `preprocessing.yml` terkonfigurasi secara otomatis untuk berjalan saat ada push ke dataset raw atau ke script otomasi. Workflow akan menjalankan pipeline preprocessing, lalu mem-commit kembali file preprocessing terbaru jika terdapat perubahan.
