# Ringkasan Paket Kerja 4 - Evaluasi per Sumber Anotasi & Analisis Galat

Dihasilkan otomatis oleh `uas/paket-4/paket4_evaluasi_sumber_error.py`.
Model: TF-IDF unigram + Logistic Regression (C=0,3; class_weight=balanced), SEED 2026,
split 80:20 terstratifikasi (319 latih / 80 uji) - identik dengan pengujian utama.

## 1. Evaluasi per sumber anotasi (80 data uji)

| Subset | n | Negatif/Netral aktual | Accuracy | Macro F1 | F1 Negatif | F1 Netral |
|---|---|---|---|---|---|---|
| Validasi manual tim | 40 | 39/1 | 80,00% | 44,44% | 88,89% | 0,00% |
| Leksikon (otomatis) | 40 | 10/30 | 72,50% | 70,25% | 62,07% | 78,43% |
| **Total** | 80 | 49/31 | 76,25% | 74,49% | 81,19% | 67,80% |

**Cara membaca:**
- Subset manual memiliki Accuracy lebih tinggi (80,00%) tetapi Macro F1 sangat rendah (44,44%).
  Penyebabnya distribusi kelas: dari 40 data manual hanya 1 yang Netral, dan data itu
  tidak terprediksi benar, sehingga F1 Netral = 0 dan Macro F1 (rata-rata dua kelas) jatuh. Accuracy di subset ini
  terutama mencerminkan kelas Negatif. Jadi angka Macro F1 subset manual **tidak boleh** dibaca sebagai "model buruk
  pada data manual" - jumlah Netral terlalu sedikit untuk diukur.
- Subset leksikon didominasi kelas Netral (30 dari 40). Accuracy lebih rendah (72,50%),
  dan sebagian besar kesalahannya adalah komentar berlabel Netral yang diprediksi Negatif (lihat bagian 2).
- Perbedaan ini menunjukkan bahwa **komposisi sumber label memengaruhi hasil evaluasi**: label manual condong ke Negatif
  karena 192 data manual dipilih berdasarkan prioritas audit (tidak acak), sedangkan label leksikon condong ke Netral.

## 2. Analisis 19 prediksi keliru

Total kesalahan: **19** dari 80 (11 Netral -> Negatif, 8 Negatif -> Netral).
- 10 dari 11 kesalahan "Netral -> Negatif" berasal dari label **leksikon**.
- 7 dari 8 kesalahan "Negatif -> Netral" berasal dari label **manual tim**.
- 19 dari 19 kesalahan terjadi saat model **ragu-ragu** (probabilitas kelas terpilih < 0,60;
  tertinggi 0,58). Artinya model tidak "yakin salah" - kesalahan terkonsentrasi
  pada komentar di dekat batas keputusan.

| Pola kesalahan | Jumlah | Netral->Negatif | Negatif->Netral | ID_Baris |
|---|---|---|---|---|
| A. Dugaan label acuan keliru (leksikon) | 7 (36,8%) | 7 | 0 | 110, 154, 167, 181, 238, 306, 309 |
| B. Sindiran/sarkasme implisit | 6 (31,6%) | 0 | 6 | 2, 67, 81, 83, 100, 113 |
| C. Kosakata tidak dikenal / salah ketik | 1 (5,3%) | 0 | 1 | 240 |
| D. Komentar pendek/ambigu tanpa konteks | 4 (21,1%) | 3 | 1 | 43, 16, 39, 356 |
| E. Bias kata topik/negasi | 1 (5,3%) | 1 | 0 | 58 |

Rincian per komentar (teks mentah, probabilitas, kata pendorong prediksi, penjelasan) ada di
`outputs/tables/error_analysis_19_salah.csv`.

## 3. Mengapa F1 Netral (67,80%) lebih rendah daripada F1 Negatif (81,19%)?

1. **Ketidakseimbangan kelas.** Data latih berisi 197 Negatif vs 122 Netral, sehingga model
   punya lebih banyak contoh kosakata Negatif. Walaupun `class_weight="balanced"` sudah menyeimbangkan bobot kelas,
   variasi kosakata Netral yang dipelajari tetap lebih sedikit, sehingga kelas minoritas umumnya mendapat F1 lebih rendah.
2. **Recall Netral rendah karena 11 komentar Netral diprediksi Negatif.** Sebagian besar komentar ini berlabel leksikon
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
