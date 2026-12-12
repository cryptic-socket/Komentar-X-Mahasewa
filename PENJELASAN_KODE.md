# Penjelasan kode `optimasi_model_sentimen.py`

## Tujuan program

Menguji seluruh **401 komentar** dengan memprioritaskan **192 keputusan label dari tim**. Program tidak mengubah file sumber; semua hasil baru tersimpan di `hasil_optimasi`.

## Bagian-bagian fungsi

| Fungsi | Apa yang dikerjakan | Mengapa perlu |
|---|---|---|
| `read_data()` | Membaca CSV sebagai teks dan menjaga kolom kosong tetap terdeteksi | Menghindari ID/label berubah tipe secara diam-diam |
| `normalize()` | Menyamakan kapital dan spasi untuk pencocokan komentar | Memastikan ID baris review merujuk ke teks yang benar |
| `combine()` | Menggabungkan 192 label final ke 401 baris, melacak `Sumber_Label`, mengaudit perubahan, deduplikasi | Tidak mencampurkan label manusia dan otomatis tanpa jejak; menghindari kebocoran teks identik |
| `negasi_aman()` | Menyediakan alternatif teks dengan filler dibuang tanpa menghapus kata `tidak`, `bukan`, `belum` | Mencoba mengurangi hilangnya negasi saat NLP |
| `candidate_specs()` | Membuat 60 kombinasi 3 sumber teks × 5 ekstraksi fitur × 4 model/parameter | Menguji pilihan kata, bigram, karakter, serta algoritma secara sistematis |
| `cv_on_train()` | Cross-validation 3-fold hanya di 319 data training; menjaga campuran sumber+kelas | Memilih model tanpa mengintip hasil testing |
| `score()` | Menghitung accuracy, macro F1 dan balanced accuracy | Akurasi saja kurang informatif bila kelas tidak seimbang |
| `old_svm()` dan `nb_baseline()` | Menyediakan algoritma pembanding | Mengetahui apakah konfigurasi baru benar memberi keuntungan |
| `nested_cv()` | CV 4-fold bagian luar, CV 3-fold bagian dalam; model dipilih pada inner-fold | Estimasi ketahanan model terhadap perubahan pembagian data |
| `plot_bar_label()`, `plot_cm()`, `plot_comparison()` | Menyimpan grafik jumlah label, confusion matrix, dan metrik | Menjelaskan hasil untuk laporan/presentasi |
| `main()` | Mengatur seluruh proses dan menyimpan model `.joblib` | Satu perintah untuk reproduksi semua hasil |

## Bagaimana model mengubah teks jadi angka?

`TfidfVectorizer` mengubah kata atau rangkaian karakter menjadi fitur numerik berdasarkan frekuensi dan kelangkaannya di kumpulan teks. `LogisticRegression` lalu mempelajari bobot fitur untuk memperkirakan kelas Negatif atau Netral. Kata seperti `tidak` atau `bukan` sangat bergantung pada konteks; model bag-of-words tidak otomatis memahami ironi/sarkasme.

## Konfigurasi model terpilih

- **Teks:** `Komentar_Final_AI` (hasil NLP yang tersimpan dalam dataset asli).
- **Fitur:** TF-IDF unigram (kata tunggal), `sublinear_tf=True`.
- **Klasifikasi:** Logistic Regression, `C=0.3`, `class_weight='balanced'`.
- **Pemilihan:** rata-rata Macro F1 tertinggi dari 3-fold CV pada training.
- **Pengujian:** satu kali pada 80 data test dengan ID yang sama seperti metode lama.

Pilihan Logistic Regression `C=1` mendapatkan skor testing lebih besar, tetapi **tidak dipilih sebagai model utama** karena rata-rata Macro F1 di CV training lebih rendah. Mengubah model semata-mata karena test lebih tinggi akan membuat evaluasi bias.

## Cara membaca hasil

- `07_perbandingan_model_test.csv`: bandingkan kelas mayoritas, Naive Bayes, SVM lama, model CV terpilih, dan alternatif eksploratif.
- `08_confusion_matrix.csv`: baris = label gabungan, kolom = prediksi; diagonal = benar.
- `08_evaluasi_per_sumber_label.csv`: lihat perbedaan akurasi pada komentar berlabel manual vs lexicon.
- `08_komentar_salah_prediksi.csv`: teliti kesalahan prediksi yang mencurigakan, **jangan otomatis membalik label untuk menaikkan angka**.
- `11_ringkasan_hasil.json`: semua angka kunci dari satu kali run yang dapat diulang.

## Batasan yang wajib ditulis dalam laporan

1. Kelas **Positif** tidak ada setelah koreksi: penelitian saat ini klasifikasi **biner**.
2. Ada 209 label lexicon belum direview: bukan ground truth seluruh dataset.
3. Sebanyak 192 review dipilih dengan heuristik prioritas, sehingga hasil pada subset manual tidak mewakili seluruh data secara acak.
4. Data uji 80 komentar telah diperiksa di eksperimen sebelumnya; gunakan nested CV sebagai penilaian kestabilan tambahan.
5. Keberadaan dugaan dalam komentar X tidak membuktikan benar/tidaknya dugaan tersebut.
---

# Penjelasan kode `uas_eda_klasifikasi.py` (UAS Data Mining)

> **Catatan versi:** Bagian pertama dokumen ini tetap menjelaskan `optimasi_model_sentimen.py` pada paket **Mahasewa-Rapi**. Bagian berikut menjelaskan `uas_eda_klasifikasi.py` versi perbaikan yang dapat mencari CSV pada folder repository. Keduanya berbeda, walaupun sama-sama mengklasifikasikan sentimen.

## Tujuan program UAS

Menyajikan alur **Data Understanding, EDA, pemodelan, dan evaluasi** untuk keperluan UAS menggunakan data kelompok Mahasewa. Program membaca **442 komentar mentah** sebagai sumber informasi awal dan **401 komentar yang telah memiliki label final** sebagai dasar EDA sentimen dan klasifikasi. Setelah dua teks duplikat dihapus, **399 komentar unik** digunakan untuk pemodelan.

Program UAS **tidak menjalankan scraping, tidak membuat ulang 192 keputusan label manual, dan tidak mengubah 442 komentar mentah menjadi 401 komentar dari awal**. Tahap tersebut berasal dari pekerjaan kelompok sebelumnya. File hasil RegExp terpisah (432 komentar) juga **tidak digunakan sebagai input model UAS**.

## Data masukan dan keluaran

| File/kolom | Fungsi |
|---|---|
| `dataset_komentar_x.csv` (442 baris, kolom `Komentar`) | Menyediakan jumlah dan struktur dasar data mentah. |
| `dataset_401_label_gabungan.csv` (401 baris) | Dataset utama; mengandung komentar yang sudah diproses serta label akhir. |
| `Komentar_Bersih` | Dipakai untuk menghitung panjang/frekuensi kata dan mengidentifikasi teks duplikat. |
| `Komentar_Final_AI` | **Input teks** yang diubah menjadi fitur TF-IDF saat pemodelan. |
| `Label_Final` | **Target klasifikasi**, dengan kelas `Negatif` dan `Netral`. |
| `Sumber_Label` | Membedakan label hasil review manual dan label leksikon yang belum direview. |
| Folder `hasil/` | Menyimpan grafik, CSV evaluasi, ringkasan, dan model `.joblib`. |

**Lokasi CSV:** Versi kode UAS yang diperbaiki mencari berkas pada beberapa lokasi, termasuk `data/`, root repository, `hasil_optimasi_model/`, dan `hasil_optimasi/`. Jika berkas tidak ada, program memberi pesan lokasi yang diperiksa.

## Bagian-bagian fungsi UAS

| Fungsi | Apa yang dikerjakan | Mengapa perlu |
|---|---|---|
| `make_model()` | Menyusun pipeline **TF-IDF + algoritma klasifikasi** (Dummy, Naive Bayes, Logistic Regression, atau Linear SVM). | Agar ekstraksi fitur dipelajari hanya dari data training masing-masing fold, sehingga menghindari kebocoran data. |
| `json_dump()` | Menyimpan ringkasan angka dan konfigurasi ke JSON. | Memudahkan pengecekan hasil dan pengambilan angka untuk laporan. |
| `save_bar_chart()` | Membuat grafik batang sederhana. | Membantu visualisasi distribusi kelas. |
| `eda()` | Menghitung jumlah data, distribusi label/sumber label, panjang komentar bersih, 25 kata paling sering, serta membuat dua grafik. | Mendukung tahapan Data Understanding dan EDA. |
| `train_and_evaluate()` | Membagi 399 data unik menjadi training/testing, menjalankan 5-fold CV, memilih model, menghitung precision/recall/F1/accuracy, menyimpan confusion matrix serta prediksi salah. | Menyediakan eksperimen dan metrik yang diminta UAS. |
| `main()` | Membaca argumen, mencari dan memeriksa CSV, menangani duplikasi, menjalankan EDA dan modeling, atau memprediksi komentar baru dengan model tersimpan. | Mengatur seluruh alur program dari satu perintah. |

## Urutan kerja program UAS

1. **Baca data:** 442 komentar mentah dan 401 komentar yang sudah diberi label final.
2. **Periksa data:** keberadaan kolom, label valid, serta komentar dengan isi sama.
3. **Data Preparation:** buang dua komentar duplikat sehingga tersisa 399 teks unik. Tidak melakukan ulang seluruh pembersihan/pelabelan lama.
4. **EDA:** tampilkan distribusi Negatif–Netral, asal label, statistik panjang komentar, dan frekuensi 25 kata teratas. EDA teks ini dihitung terutama dari **401 komentar berlabel**; untuk file mentah, kode saat ini baru mencatat jumlah baris dan nama kolom.
5. **Split data:** 399 komentar menjadi **319 training** dan **80 testing** secara *stratified*.
6. **Pilih model:** bandingkan **Dummy mayoritas** (baseline), **Naive Bayes**, **Logistic Regression**, dan **Linear SVM** dengan **5-fold cross-validation pada 319 data training**. Model non-baseline dipilih berdasarkan rerata **Macro F1** tertinggi.
7. **Uji model:** latih model pada data training lalu evaluasi pada 80 data testing; simpan accuracy, precision, recall, F1-score per kelas, confusion matrix, serta komentar salah prediksi.
8. **Simpan untuk demo:** setelah evaluasi, latih ulang jenis model terpilih pada seluruh 399 komentar unik dan simpan dalam `hasil/08_model_akhir.joblib`. **Nilai testing berasal dari model yang dilatih pada 319 data, bukan dari model demo yang sudah dilatih ulang pada 399 data.**

## Konfigurasi dan arti metrik

- **Fitur:** TF-IDF *unigram* (`ngram_range=(1,1)`, `sublinear_tf=True`). Ini **bukan Word2Vec/CBOW**.
- **Algoritma kandidat:** Dummy mayoritas, Multinomial Naive Bayes, Logistic Regression (`C=0.3`, `class_weight='balanced'`), Linear SVM (`C=1`, `class_weight='balanced'`).
- **Split:** 80:20 dengan `random_state=2026` dan stratifikasi kelas.
- **Validasi pemilihan model:** 5-fold CV, dengan **Macro F1** sebagai patokan.
- **Evaluasi akhir:** accuracy, macro precision, macro recall, macro F1, balanced accuracy, F1 tiap kelas, dan confusion matrix.

**Cara membaca angka:** Accuracy menunjukkan persentase prediksi benar; precision menunjukkan ketepatan prediksi per kelas; recall menunjukkan bagian kelas yang berhasil ditemukan; F1 menyeimbangkan precision dan recall. **Macro F1** memberi bobot sama pada kelas Negatif dan Netral.

Pada eksperimen UAS yang telah dijalankan sebelumnya, Logistic Regression menjadi model terpilih, dengan **5-fold CV Macro F1 sekitar 69,70%**, lalu pada **80 data test** menghasilkan **accuracy 76,25%** (61 benar) dan **Macro F1 74,49%**. Angka tersebut merujuk pada konfigurasi dan pembagian data UAS, bukan angka yang harus selalu identik dengan hasil script optimasi lama.

## Berkas keluaran utama UAS

| Berkas dalam `hasil/` | Isi |
|---|---|
| `00_ringkasan_data.json` | Statistik dataset, kelas, panjang teks, dan asal label. |
| `grafik_01_label.png`, `grafik_02_panjang_komentar.png` | Distribusi label dan panjang komentar. |
| `01_frekuensi_kata_25_teratas.csv` | Daftar frekuensi 25 kata. |
| `02_perbandingan_cross_validation.csv` | Rerata dan variasi Macro F1 dari 5-fold CV per model. |
| `03_perbandingan_model_test.csv` | Perbandingan metrik model pada data test (tidak digunakan memilih pemenang). |
| `04_precision_recall_f1_per_kelas.csv`, `04_classification_report.txt` | Evaluasi tiap kelas dan rata-ratanya. |
| `05_confusion_matrix.csv`, `grafik_03_confusion_matrix.png` | Ringkasan prediksi benar dan salah menurut kelas. |
| `06_prediksi_data_test.csv`, `07_komentar_salah_prediksi.csv` | Hasil per komentar dan daftar prediksi salah. |
| `08_model_akhir.joblib` | Model yang telah dilatih ulang pada seluruh data unik untuk demo. |
| `09_ringkasan_hasil_eksperimen.json`, `10_ringkasan_untuk_laporan.txt` | Ringkasan hasil yang dapat dipakai saat menulis laporan. |

## Hubungan dengan CRISP-DM dan keterbatasan

- **Business Understanding:** menentukan tujuan klasifikasi opini dalam komentar X.
- **Data Understanding:** membaca struktur dataset dan melakukan EDA (namun EDA mentah 442 komentar masih perlu diperdalam jika ingin mengevaluasi URL, spam, mention, dan lain-lain).
- **Data Preparation:** memakai dataset yang sudah dibersihkan/diberi label pada proyek sebelumnya, kemudian deduplikasi.
- **Modeling:** TF-IDF dan perbandingan algoritma pada data training.
- **Evaluation:** cross-validation serta precision, recall, F1-score, dan confusion matrix pada testing.
- **Deployment/demonstrasi:** menyimpan model dan menyediakan opsi `--prediksi`; belum merupakan sistem produksi.

Keterbatasan yang tetap harus disebutkan: **209 dari 401 label masih berasal dari leksikon**, **192 review manual bukan sampel acak**, **kelas Positif tidak tersedia**, serta data test sudah pernah dieksplorasi pada rangkaian tugas sebelumnya. Jangan mengklaim hasil akurasi sebagai kebenaran label seluruh komentar atau bukti atas dugaan yang dibahas pengguna X.

## Cara menjalankan UAS

```powershell
python uas_eda_klasifikasi.py
```

Untuk mencoba prediksi setelah model berhasil disimpan:

```powershell
python uas_eda_klasifikasi.py --prediksi "contoh komentar mahasiswa"
```

---

# Perbedaan dua program — ringkasan mudah

**Bayangkan kalian sedang mengerjakan satu proyek yang sama:**

- `optimasi_model_sentimen.py` = **bagian eksperimen mendalam**. Memeriksa dan menggabungkan label hasil review, mencoba banyak kombinasi teks/fitur/model (**60 konfigurasi**), menggunakan **3-fold CV** untuk memilih model dan **nested CV** sebagai pemeriksaan tambahan. Tujuannya mencari konfigurasi yang masuk akal dan menguji ketahanannya.
- `uas_eda_klasifikasi.py` = **bagian demonstrasi analisis UAS**. Memakai **dataset berlabel akhir yang sudah jadi**, membuat EDA yang relevan, membandingkan **empat model dengan konfigurasi yang ditetapkan**, memakai **5-fold CV**, lalu menyimpan metrik yang wajib untuk laporan. Tidak membuat ulang label dan tidak mencoba 60 konfigurasi.

| Pertanyaan | `optimasi_model_sentimen.py` (Mahasewa-Rapi) | `uas_eda_klasifikasi.py` |
|---|---|---|
| Fokus utama | Audit label dan **optimasi model** | **EDA + alur UAS + evaluasi klasifikasi** |
| Masukan | Data berlabel awal + hasil review manual 192 komentar | Data mentah + **file label gabungan akhir** yang sudah tersedia |
| Menggabungkan label manual? | **Ya** | **Tidak** |
| Jumlah variasi utama | 60 kombinasi teks/fitur/parameter, ditambah baseline | 4 kandidat dengan konfigurasi tetap, termasuk baseline |
| Validasi pemilihan | 3-fold CV | 5-fold CV |
| Nested CV | Ada | Tidak ada |
| EDA | Lebih banyak terkait perubahan/asal label dan hasil model | Distribusi kelas, panjang komentar, dan frekuensi kata |
| Hasil | `hasil_optimasi/` | `hasil/` |
| Cocok untuk | Menjelaskan **bagaimana konfigurasi model dipilih** | **Program utama** untuk demonstrasi tugas UAS |

**Kenapa rasanya sama?** Karena keduanya memakai dataset sentimen yang sama, sama-sama dapat menggunakan **TF-IDF + Logistic Regression**, sama-sama melakukan split data, cross-validation, dan evaluasi. **Bukan dua tahap yang wajib dijalankan berurutan setiap kali**. Untuk menjalankan UAS, cukup gunakan `uas_eda_klasifikasi.py` **jika file `dataset_401_label_gabungan.csv` sudah ada**. Jalankan script optimasi lagi hanya ketika perlu membuat ulang label gabungan atau mengulang eksperimen optimasi.

**Penting:** Hasil kedua script tidak wajib identik karena pemilihan konfigurasi, prosedur validasi, dan *random seed* berbeda (`42` pada script optimasi versi ini, `2026` pada script UAS).
