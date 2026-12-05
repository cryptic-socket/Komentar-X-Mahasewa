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
