# Ringkasan Paket Kerja 4 - Evaluasi per Sumber Anotasi & Analisis Galat

Dihasilkan otomatis oleh `uas/paket-4/paket4_evaluasi_sumber_error.py`.
Model: TF-IDF unigram + Logistic Regression (C=0,3; class_weight=balanced), SEED 2026,
split 80:20 terstratifikasi (317 latih / 80 uji) dari 397 data unik - identik dengan pengujian utama.

## 1. Evaluasi per sumber anotasi (80 data uji)

| Subset | n | Negatif/Netral aktual | Accuracy | Macro F1 | F1 Negatif | F1 Netral |
|---|---|---|---|---|---|---|
| Validasi manual tim | 40 | 39/1 | 77,50% | 43,66% | 87,32% | 0,00% |
| Leksikon (otomatis) | 40 | 10/30 | 70,00% | 68,00% | 60,00% | 76,00% |
| **Total** | 80 | 49/31 | 73,75% | 71,81% | 79,21% | 64,41% |

**Cara membaca:**
- Subset manual memiliki Accuracy lebih tinggi (77,50%) tetapi Macro F1 sangat rendah (43,66%).
  Penyebabnya distribusi kelas: dari 40 data manual hanya 1 yang Netral, dan data itu
  tidak terprediksi benar, sehingga F1 Netral = 0 dan Macro F1 (rata-rata dua kelas) jatuh. Accuracy di subset ini
  terutama mencerminkan kelas Negatif. Jadi angka Macro F1 subset manual **tidak boleh** dibaca sebagai "model buruk
  pada data manual" - jumlah Netral terlalu sedikit untuk diukur.
- Subset leksikon didominasi kelas Netral (30 dari 40). Accuracy lebih rendah (70,00%),
  dan sebagian besar kesalahannya adalah komentar berlabel Netral yang diprediksi Negatif (lihat bagian 2).
- Perbedaan ini menunjukkan bahwa **komposisi sumber label memengaruhi hasil evaluasi**: label manual condong ke Negatif
  karena 192 data manual dipilih berdasarkan prioritas audit (tidak acak), sedangkan label leksikon condong ke Netral.

## 2. Analisis 21 prediksi keliru

Total kesalahan: **21** dari 80 (12 Netral -> Negatif, 9 Negatif -> Netral).
- 11 dari 12 kesalahan "Netral -> Negatif" berasal dari label **leksikon**.
- 8 dari 9 kesalahan "Negatif -> Netral" berasal dari label **manual tim**.
- 21 dari 21 kesalahan terjadi saat model **ragu-ragu** (probabilitas kelas terpilih < 0,60;
  tertinggi 0,575). Artinya model tidak "yakin salah" - kesalahan terkonsentrasi
  pada komentar di dekat batas keputusan.

| Pola kesalahan | Jumlah | Netral->Negatif | Negatif->Netral | ID_Baris |
|---|---|---|---|---|
| A. Dugaan label acuan keliru (leksikon) | 7 (33,3%) | 7 | 0 | 110, 154, 167, 181, 238, 306, 309 |
| B. Sindiran/sarkasme implisit | 7 (33,3%) | 0 | 7 | 2, 67, 81, 83, 100, 113, 124 |
| C. Kosakata tidak dikenal / salah ketik | 1 (4,8%) | 0 | 1 | 240 |
| D. Komentar pendek/ambigu tanpa konteks | 4 (19,0%) | 3 | 1 | 43, 16, 39, 356 |
| E. Bias kata topik/negasi | 2 (9,5%) | 2 | 0 | 290, 349 |

Rincian per komentar (teks mentah, probabilitas, kata pendorong prediksi, penjelasan) ada di
`outputs/tables/error_analysis_21_salah.csv`.

## 3. Mengapa F1 Netral (64,41%) lebih rendah daripada F1 Negatif (79,21%)?

1. **Ketidakseimbangan kelas.** Data latih berisi 196 Negatif vs 121 Netral, sehingga model
   punya lebih banyak contoh kosakata Negatif. Walaupun `class_weight="balanced"` sudah menyeimbangkan bobot kelas,
   variasi kosakata Netral yang dipelajari tetap lebih sedikit, sehingga kelas minoritas umumnya mendapat F1 lebih rendah.
2. **Recall Netral rendah karena 12 komentar Netral diprediksi Negatif.** Sebagian besar komentar ini berlabel leksikon
   dan berisi ejekan/umpatan (mis. "muka muka penjahat semua", "muka kang parkir anjir"). Secara isi, prediksi Negatif
   model justru masuk akal - masalahnya kemungkinan **label acuan leksikon yang keliru** (pola A).
3. **Kata-kata topik bersifat ambigu.** Kata seperti "mahasiswa", "muka", "bukan", "kampus" muncul di kedua kelas,
   tetapi lebih sering di komentar Negatif, sehingga komentar Netral yang memuat kata tersebut terdorong ke Negatif (pola E).
4. **Sebaliknya**, komentar Negatif yang berupa sindiran halus tanpa kata kasar (pola B) diprediksi Netral karena
   TF-IDF unigram tidak menangkap nada, ironi, atau konteks video.

## 4. Implikasi dan saran (untuk bab Evaluasi / Kesimpulan)

- Prioritaskan **review manual pada 209 label leksikon**, terutama komentar Netral yang mengandung umpatan/ejekan.
- Tambah contoh kelas Netral dan contoh sindiran agar model belajar pola implisit.
- Pertimbangkan fitur bigram/karakter n-gram atau kamus kata kasar & bahasa daerah (Sunda/Jawa) dan normalisasi typo.
- Hasil berasal dari **satu kali pembagian data** (80 data uji); subset 40 data per sumber terlalu kecil untuk
  kesimpulan statistik yang kuat, sehingga temuan ini bersifat diagnostik.
