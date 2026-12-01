# Klasifikasi Penyakit Daun Pisang

Penelitian ini mengevaluasi ANN berbasis 288 fitur histogram RGB, HSV, dan CIElab pada 897 citra BananaLSD hasil kurasi. Evaluasi mencakup satu stratified holdout dan lima lipatan stratified cross-validation, serta eksperimen SVM, validasi silang berlapis, dan ablasi ruang warna.

## Lingkungan

Python 3.13.12. Jalankan perintah dari direktori induk `projects/` dengan lingkungan Python terisolasi.

```bash
python -m pip install tensorflow==2.21.0 keras==3.15.1 opencv-python==5.0.0.93 numpy==2.5.4 pandas==3.1.1 scikit-learn==1.9.1 matplotlib==3.11.2
```

## Dataset dan pembagian

Gunakan [BananaLSD versi 1](https://doi.org/10.17632/9tb7k297ff.1), berlisensi CC BY 4.0. Ambil citra dari *Original Set* sesuai pasangan `kelas` dan `nama_berkas` pada baris `stratified_holdout` di `projects/manifest_pembagian_bananalSD.csv`. Salin 897 citra itu ke `projects/dataset/<kelas>/<nama_berkas>`, dengan folder kelas `cordana`, `healthy`, `pestalotiopsis`, dan `sigatoka`. Pertahankan nama berkas asli.

Manifest mencatat keanggotaan partisi sebelum augmentasi untuk satu holdout dan lima lipatan, dengan 5.382 baris data. Kolom `putaran` kosong pada holdout. Pembagian dan pelatihan menggunakan seed 42. Augmentasi rotasi dilakukan pada partisi latih setelah pembagian.

## Menjalankan eksperimen

Jalankan tahapan berikut secara berurutan pada salinan baru proyek jika kamu ingin mempertahankan hasil percobaan lama.

```bash
python -m projects.pembagian_dataset.pembagian_dataset
python -m projects.augmentasi.augmentasi
python -m projects.preprocessing.median_filter.median_filter
python -m projects.preprocessing.clahe.clahe
python -m projects.preprocessing.konversi_ruang_warna.konversi_ruang_warna
python -m projects.ekstraksi_fitur.ekstraksi_fitur
python -m projects.early_fusion.early_fusion
python -m projects.klasifikasi.klasifikasi
python -m projects.evaluasi.evaluasi
```

Setelah evaluasi ANN selesai, jalankan eksperimen tambahan berikut. Ablasi memakai prediksi out-of-fold ANN pada `projects/evaluasi/outputs/5_fold/predictions_oof.csv` sebagai acuan konfigurasi lengkap.

```bash
python -m projects.perbandingan.svm
python -m projects.nested_cv_ann
python -m projects.ablasi_warna
```

Hasil ANN tersimpan di `projects/evaluasi/outputs/` dan hasil SVM di `projects/perbandingan/outputs/`. Hasil penyetelan berlapis dan ablasi masing-masing dibuat di `projects/outputs_nested_cv/run_*` dan `projects/outputs_ablasi_warna/run_*`.

Untuk repositori, pertahankan folder `projects/` beserta struktur subfolder kode dan manifest. Folder `outputs/` dan hasil eksperimen tambahan dapat dibuat kembali dengan menjalankan perintah di atas.
