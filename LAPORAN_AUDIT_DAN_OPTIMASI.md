# Laporan Audit, Perapian, dan Optimasi Model Sentimen

**Objek analisis:** Komentar pengguna X tentang demonstrasi mahasiswa yang diduga dibayar untuk mendukung pemerintah. Analisis opini tidak membuktikan kebenaran dugaan tersebut.

## A. Sumber data dan status label

| Tahap | Jumlah | Keterangan |
|---|---:|---|
| Dataset mentah dari scraper | 442 | `data/mentah/dataset_komentar_x.csv` |
| Mengandung `@txtruangpodcast` | 412 | 30 komentar tanpa mention tidak lolos filter versi lama |
| Setelah cleaning teks | 401 | 11 komentar lainnya tidak masuk dataset bersih |
| Dataset berlabel otomatis | 401 | Negatif 149, Netral 233, Positif 19 |
| Hasil review manual tim | 192 | Negatif 180, Netral 12, Positif 0 |
| Label lexicon yang tidak direview | 209 | Masih berasal dari kamus otomatis |
| Label yang berubah setelah review | 104 | Dibanding label lexicon awal pada 192 baris |
| Dataset 401 setelah penggabungan | **401** | **Negatif 248, Netral 153, Positif 0** |
| Komentar unik untuk pemodelan | **399** | Dua baris duplikat teks dihapus sebelum split |

**Catatan:** 192 komentar direview melalui seleksi prioritas, bukan pengambilan sampel acak. Sebanyak 209 label lain belum divalidasi manusia. Oleh sebab itu hasil evaluasi terhadap 401 label campuran bukan hasil akurasi terhadap ground truth 401 komentar.

## B. Masalah kode dan folder awal yang ditemukan

1. Direktori bercampur antara skrip pengumpulan data, preprocessing, model pertama, eksperimen sementara, dan output dari beberapa periode. Folder seperti `hasil_evaluasi`, `hasil_analisis_sementara`, serta `hasil_optimasi_model` bisa membuat hasil lama keliru dianggap sebagai hasil terbaru.
2. README awal masih menyebut hasil 65,43% dan Naive Bayes sebagai model utama; eksperimen sudah berkembang, sehingga dokumentasi tidak sinkron dengan keadaan terakhir.
3. Filter awal berbasis mention `@txtruangpodcast` tidak sama dengan validasi relevansi isi secara manual. Beberapa komentar relevan dapat terbuang jika tidak mengandung mention.
4. Sekitar setengah label berasal dari penilaian manual, setengah lainnya lexicon. Kedua sumber sangat berbeda distribusinya: review manual 180/192 Negatif, lexicon belum direview 141/209 Netral. Ini dapat mengaburkan pembelajaran sentimen.
5. Kelas Positif hilang setelah review. Proyek sekarang merupakan **klasifikasi biner Negatif–Netral**, bukan tiga kelas. Tidak ada cara yang sah untuk mengukur recall kelas Positif tanpa contoh berlabel Positif.
6. Data `Komentar_Final_AI` kehilangan sebagian kata negasi dari dataset lama (misalnya `tidak` atau `belum`). Kode baru mencoba tiga representasi teks dan menyediakan `Teks_Negasi_Aman`, tetapi **tidak mengubah dataset asli secara diam-diam**.
7. Paket asli berisi file sesi browser `state.json` dan direktori Git. Keduanya dikeluarkan dari paket baru untuk mengurangi risiko membagikan cookie/sesi autentikasi. Cabut sesi jika file pernah terekspos publik.

## C. Metodologi pengujian yang dijalankan

1. Gabungkan label manual berdasarkan `ID_Baris`, **dan cek kecocokan teks** sebelum mengganti label.
2. Simpan metadata `Sumber_Label` untuk membedakan `Manual_tim` dari `Lexicon_belum_direview`.
3. Deduplikasi teks sebelum pembagian data untuk mencegah komentar identik muncul di train dan test.
4. Bagi 399 teks unik menggunakan **train 319 (80%)** dan **test 80 (20%)**, `random_state=42` dan stratifikasi label. Split sesuai eksperimen SVM sebelumnya sehingga perbandingan pada baris uji sama.
5. Uji **60 konfigurasi**: tiga versi teks × lima jenis TF-IDF × empat algoritma/parameter; pilih model dengan rata-rata **Macro F1 3-fold cross-validation pada train saja**. Fold training juga menjaga proporsi sumber label dan kelas.
6. Lakukan pengujian pada 80 baris yang sama untuk model Dummy, Naive Bayes, SVM lama, model CV terpilih, dan konfigurasi alternatif **sebagai eksplorasi**.
7. Jalankan **nested cross-validation** 4-fold outer × 3-fold inner pada 399 data untuk memeriksa sensitivitas terhadap pembagian data, memakai daftar kandidat yang sudah ditetapkan.
8. Latih model akhir pada 399 teks unik setelah selesai membandingkan, lalu simpan `10_model_akhir.joblib`.

## D. Hasil pengujian pada data yang sama

| Model | Akurasi test | Macro F1 test | Prediksi benar |
|---|---:|---:|---:|
| Dummy (selalu kelas mayoritas) | 61,25% | 0,3798 | 49/80 |
| Multinomial Naive Bayes | 62,50% | 0,4141 | 50/80 |
| Linear SVM lama | 71,25% | 0,7020 | 57/80 |
| **Model CV terpilih: Logistic Regression + unigram TF-IDF `Komentar_Final_AI`, C=0,3** | **76,25%** | **0,7607** | **61/80** |
| Alternatif Logistic Regression dengan C=1 | 81,25% | 0,8089 | 65/80 |

**Penting:** Meskipun alternatif `C=1` mencapai 81,25%, ia tidak berada di peringkat pertama pada CV training (Macro F1 CV 0,7034 dibanding 0,7098 milik `C=0,3`). Karena set testing sudah dilihat beberapa kali pada rangkaian percobaan, **81,25% tidak boleh dipakai sebagai bukti keunggulan model terpilih**. Alternatif tersebut hanya dicatat untuk eksplorasi/penelitian selanjutnya.

### Confusion matrix model terpilih

| Aktual ↓ / Prediksi → | Negatif | Netral |
|---|---:|---:|
| Negatif (49) | **34** | 15 |
| Netral (31) | 4 | **27** |

- **Recall Negatif = 34/49 = 69,4%**. Masih ada 15 komentar bernada Negatif menurut label gabungan yang salah dianggap Netral.
- **Recall Netral = 27/31 = 87,1%**. Empat komentar Netral salah dinilai Negatif.
- **Macro F1 test = 0,7607**, tidak sekadar angka akurasi.

### Hasil menurut sumber label (80 komentar uji)

| Sumber label di test | Jumlah | Akurasi model terpilih |
|---|---:|---:|
| Manual tim | 39 | **71,79%** (28/39) |
| Lexicon belum direview | 41 | **80,49%** (33/41) |

Hati-hati menafsirkan angka khusus manual: di subset testing manual terdapat 37 Negatif dan hanya **2 Netral**. Ini terlalu sedikit untuk menyatakan kemampuan model mengenali Netral berdasarkan ground truth manusia telah kuat.

### Pemeriksaan cross-validation tambahan

- **CV 3-fold pada train**, konfigurasi utama: rata-rata **Macro F1 = 0,7098**.
- **Nested CV 4-fold outer × 3-fold inner** di seluruh 399 data: **akurasi 70,43%; Macro F1 0,6795**.

Perbedaan tersebut menegaskan bahwa akurasi 76,25% pada satu pembagian data **tidak pasti berlaku pada komentar baru**. Nested CV mencakup label campuran, jadi tetap tidak mengatasi keterbatasan 209 label lexicon yang belum divalidasi.

## E. Apa yang benar-benar diperbaiki?

- Model baru dipilih dari **cross-validation pada training**, bukan hanya skor tinggi di test.
- TF-IDF dihitung di dalam `Pipeline`, sehingga fit vocabulary tidak menggunakan validation/test.
- Tiga varian teks diuji, termasuk versi yang menjaga kata negasi.
- Duplikat ditangani sebelum split dan seluruh ID review diverifikasi dengan teks sumber.
- Sumber label manual/lexicon tercatat dalam hasil, sehingga perbedaan kualitas label dapat dianalisis.
- Confusion matrix, daftar komentar salah, grafik, model, dan hasil setiap konfigurasi tersimpan otomatis.
- File autentikasi/browser dan sampah eksperimen lama tidak masuk paket rapi.

## F. Prioritas perbaikan selanjutnya

1. **Audit 209 label lexicon** jika kelompok mempunyai waktu. Prioritaskan komentar Negatif yang dianggap Netral pada `08_komentar_salah_prediksi.csv` untuk mengevaluasi keterbatasan model, tetapi jangan mengubah label hanya demi menaikkan skor.
2. Putuskan tujuan klasifikasi. Jika penelitian perlu **Positif/Negatif/Netral**, kelompok perlu mengumpulkan dan memvalidasi contoh Positif; tidak bisa sekadar mensintesis label positif palsu.
3. Untuk klaim performa akademik yang kuat, kumpulkan label manusia pada **sampel uji independen** yang belum digunakan dalam pemilihan model atau perbaikan aturan.
4. Pertimbangkan mengganti proses pembersihan yang menghilangkan negasi dan memastikan definisi sentimen diarahkan pada **demonstrasi yang diteliti**, bukan kritik pemerintah pada umumnya.
5. Jika mengubah komposisi data, susun ulang pengujian secara konsisten. Jangan langsung membandingkan angka dari target label/split yang berbeda.

## G. Kesimpulan untuk presentasi

> Dari 401 komentar yang diproses, 192 direview secara manual oleh tim dan 104 label otomatis mengalami koreksi. Pemodelan menggunakan 399 komentar unik dengan 248 label Negatif dan 153 Netral pada data gabungan sebelum deduplikasi. Setelah menguji 60 konfigurasi pada training, Logistic Regression dengan TF-IDF unigram terpilih berdasarkan Macro F1 cross-validation, memperoleh akurasi testing 76,25% dan Macro F1 0,761 pada 80 komentar uji; lebih tinggi daripada Linear SVM lama 71,25% pada data uji yang sama. Namun, nested cross-validation memberikan akurasi 70,43%, dan 209 label masih berasal dari lexicon otomatis, sehingga hasil ini tetap bersifat eksploratif dan bukan bukti performa model tiga kelas pada seluruh komentar.
