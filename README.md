# Komentar-X-Mahasewa — Analisis Sentimen dan Regular Expression

Proyek Data Mining untuk menganalisis **komentar pengguna X tentang demonstrasi mahasiswa yang diduga dibayar untuk mendukung pemerintah**. Fokus penelitian adalah isi dan sentimen komentar yang dikumpulkan, **bukan pembuktian benar atau tidaknya dugaan tersebut**.

README ini mencatat alur kerja, **progres yang sudah dikerjakan**, cara menjalankan kode, serta batasan hasil analisis. Kode dan keluaran yang dimaksud mengacu pada proyek `Komentar-X-Mahasewa-Rapi` dengan `analisis_regex.py` versi revisi.

## 1. Ringkasan progres proyek

| Tahap | Status | Hasil / keterangan |
|---|---|---|
| Pengumpulan data X | Selesai | `dataset_komentar_x.csv` berisi **442 komentar mentah** |
| Preprocessing awal untuk model | Sudah tersedia | `dataset_bersih.csv` berisi **401 komentar**; hasil ini berasal dari pipeline proyek awal |
| Pelabelan sentimen | Sudah dilakukan, belum semuanya tervalidasi manual | **192 komentar** telah direview tim, **209 komentar** masih memakai label lexicon |
| Klasifikasi sentimen | Sudah dieksperimenkan | Model utama eksperimen: TF-IDF + Logistic Regression; akurasi pada satu pembagian test **76,25%** |
| Implementasi RegExp | **Selesai untuk tugas RegExp** | Cleaning pada 442 komentar mentah dan audit **14 pola** |
| Berkas tugas RegExp | **Siap dihasilkan melalui kode** | CSV hasil cleaning dan catatan insight dibuat otomatis |
| Validasi manual seluruh kecocokan RegExp | **Belum selesai** | Sampel sudah disediakan; belum semua *false positive/false negative* diaudit |

> **Perbedaan jumlah data:** `442` adalah data mentah. `432` adalah hasil cleaning khusus tugas RegExp (10 teks menjadi kosong). `401` adalah dataset dari preprocessing awal untuk model sentimen. Ketiganya berasal dari tahapan yang **berbeda**, jadi jangan menyamakan hasil RegExp 432 baris dengan dataset model 401 baris.

## 2. Progres pengerjaan Regular Expression (RegExp)

### 2.1. Persiapan data — selesai

- Menggunakan `data/mentah/dataset_komentar_x.csv` dengan **442 komentar** sebagai masukan RegExp.
- Memakai `analisis_regex.py` untuk membaca data, mendeteksi pola, dan membuat keluaran otomatis.
- Tidak menimpa dataset mentah maupun 401 komentar berlabel yang digunakan model sentimen.

### 2.2. Pembersihan teks dengan RegExp — selesai

Langkah cleaning yang diimplementasikan meliputi penghapusan URL dan mention, penghapusan tanda baca/emoji, mempertahankan isi hashtag tanpa `#`, mengubah teks menjadi huruf kecil, membatasi pengulangan huruf tertentu, menormalisasi sebagian singkatan, dan merapikan spasi. Kata negasi (misalnya `tidak`, `bukan`) tidak sengaja dihapus.

**Contoh sebelum–sesudah:**

| Sebelum | Sesudah |
|---|---|
| `@txtruangpodcast bloon banget🤣` | `bloon banget` |
| `@txtruangpodcast Si lancar tuh ngomongnya` | `si lancar tuh ngomongnya` |

**Hasil saat dijalankan:** **442** komentar mentah → **432** komentar dengan teks hasil RegExp → **10** komentar menjadi kosong. ID baris asal tetap dicatat agar proses dapat ditelusuri.

### 2.3. Deteksi pola teks dan topik — selesai

Sebanyak **14 pola RegExp** digunakan, mencakup `mention`, `url`, `hashtag`, `angka`, `huruf_berulang_3plus`, `tawa`, `negasi`, dan tujuh indikator tema: demonstrasi, mahasiswa/kampus, dugaan bayaran, mobilisasi, keaslian identitas, pemerintah, serta penampilan.

Contoh pola:

```python
'url': r'\b(?:https?://|www\.)[^\s<>]+'
'negasi': r'\b(?:tidak|tak|bukan|belum|jangan|nggak|ngga|gak|ga|gk|enggak|gada|gaada)\b'
'tema_dugaan_bayaran': r'\b(?:bayar(?:an)?|di[\s-]?bayar|nyewa|sewa(?:an)?|di[\s-]?sewa)\b'
'tema_mobilisasi': r'\b(?:mobilisasi|dimobilisasi|memobilisasi|pengerahan)\b'
```

### 2.4. Revisi berdasarkan diskusi tim — selesai

- **Cakupan sampel diperluas:** sebelumnya audit hanya mengambil contoh dari beberapa nama pola. Sekarang program menggunakan `for name in PATTERNS.keys()` agar **setiap pola** mendapat maksimal empat sampel jika ada kecocokan.
- **`mobilisasi` dipisah dari dugaan bayaran:** pengerahan peserta tidak selalu berarti peserta dibayar. Sekarang terdapat kategori `tema_mobilisasi` tersendiri.
- **Ditambahkan bukti audit:** jumlah kecocokan dan contoh per pola disimpan ke CSV, termasuk pola yang memiliki nol kecocokan.
- Perubahan tersebut memperjelas pemeriksaan RegExp, **tidak otomatis mengubah label sentimen atau akurasi model**.

### 2.5. Pengujian dan hasil teramati — selesai untuk tahap implementasi

Kode telah dijalankan kembali pada dataset di proyek. Ringkasan hasil:

| Pengukuran | Hasil |
|---|---:|
| Komentar mentah yang diproses | 442 |
| Komentar hasil cleaning yang tidak kosong | 432 |
| Komentar yang menjadi kosong | 10 |
| Pola RegExp yang diperiksa | 14 |
| Komentar mentah unik dalam gabungan sampel audit | 38 |
| Entri contoh yang dicatat berdasarkan pola | 49 |
| URL terdeteksi pada komentar mentah | 31 komentar |
| Mention terdeteksi pada komentar mentah | 413 komentar |
| Hashtag terdeteksi pada komentar mentah | 1 komentar |

Pada **401 komentar berlabel**, indikator `tema_mahasiswa_kampus` cocok dengan **132** komentar, `tema_dugaan_bayaran` dengan **38**, `tema_demonstrasi` dengan **34**, dan `tema_mobilisasi` dengan **0**. Angka-angka ini adalah **jumlah komentar yang memuat pola**, bukan banyaknya kata, label sentimen, atau bukti bahwa dugaan dalam komentar benar. Satu komentar dapat masuk beberapa tema sekaligus.

### 2.6. Catatan progres selanjutnya

- [x] Membaca dataset mentah dan membuat aturan cleaning.
- [x] Menerapkan pola RegExp dan menghasilkan CSV hasil.
- [x] Menguji seluruh pola serta mengambil sampel dari setiap kategori.
- [x] Menerapkan revisi tema mobilisasi dari diskusi tim.
- [x] Menyusun catatan/insight hasil RegExp.
- [ ] Memeriksa lebih lanjut kecocokan salah dan pola yang terlewat secara manual (*false positive* dan *false negative*), jika evaluasi ketepatan pola dibutuhkan.
- [ ] Menguji pengaruh perubahan hasil cleaning RegExp terhadap klasifikasi sentimen dalam eksperimen terpisah; **belum dilakukan**.

## 3. Berkas RegExp untuk tugas dosen

Dosen meminta tiga keluaran:

| No. | Berkas | Lokasi |
|---|---|---|
| 1 | **Raw data CSV** | `data/mentah/dataset_komentar_x.csv` |
| 2 | **Data hasil RegExp CSV** | `hasil_regex/siap_kumpul/data_hasil_regexp.csv` |
| 3 | **Catatan / insight RegExp** | `hasil_regex/siap_kumpul/catatan_insight_regexp.md` |

`data_hasil_regexp.csv` berisi **ID baris sumber dan teks yang sudah dibersihkan**, sehingga perubahan dari raw data lebih mudah diperiksa. File `hasil_regex/02_contoh_perbandingan_sebelum_sesudah.csv` tersedia sebagai bukti tambahan. Keluaran audit lain tidak harus dikumpulkan jika dosen hanya meminta tiga berkas di atas.

## 4. Cara menjalankan (Windows / VS Code)

1. Buka folder utama proyek (yang memuat `analisis_regex.py` dan `requirements.txt`) di VS Code.
2. Jalankan perintah berikut di terminal PowerShell:

```powershell
py -m pip install -r requirements.txt
py analisis_regex.py
```

3. Ambil dua hasil RegExp di `hasil_regex/siap_kumpul/`. Kode menampilkan ringkasan di terminal dan menyimpan detail pengujian di `hasil_regex/`.

Untuk menjalankan ulang **pemodelan sentimen** (alur terpisah dari tugas regex):

```powershell
py optimasi_model_sentimen.py
```

## 5. Struktur folder utama

```text
Komentar-X-Mahasewa-Rapi/
├── README.md
├── requirements.txt
├── analisis_regex.py
├── optimasi_model_sentimen.py
├── PANDUAN_REGEX_MAHASEWA.md
├── PENJELASAN_KODE.md
├── LAPORAN_AUDIT_DAN_OPTIMASI.md
├── data/
│   ├── mentah/dataset_komentar_x.csv
│   ├── antara/dataset_bersih.csv
│   ├── antara/dataset_siap_AI_konteks.csv
│   ├── model/dataset_berlabel.csv
│   └── validasi/hasil_validasi_label_192_bersih.csv
├── hasil_regex/
│   ├── siap_kumpul/
│   │   ├── data_hasil_regexp.csv
│   │   └── catatan_insight_regexp.md
│   ├── 01_audit_regex_442_mentah.csv
│   ├── 02_contoh_perbandingan_sebelum_sesudah.csv
│   ├── 05b_contoh_per_pola_regex.csv
│   └── 05c_cakupan_sampel_regex.csv
├── hasil_optimasi/
└── arsip/
```

Beberapa file `hasil_regex/` baru akan muncul setelah program dijalankan. File output lain dari model maupun RegExp tetap tersimpan di subfolder masing-masing.

## 6. Status dan keterbatasan pemodelan sentimen

- Dari 401 data berlabel, **192** label direview manual (180 Negatif, 12 Netral), sedangkan **209** masih label lexicon awal.
- Terdapat **104 perubahan label** dari 192 hasil review. Gabungannya menghasilkan **248 Negatif, 153 Netral, 0 Positif**.
- Setelah membuang dua baris teks duplikat untuk eksperimen model, ada **399 teks unik**, dibagi menjadi 319 training dan 80 testing.
- Model eksperimen yang terpilih melalui CV training adalah **TF-IDF + Logistic Regression**, dengan akurasi satu pembagian test **76,25%**. Evaluasi nested CV pada eksperimen yang tersedia menghasilkan **70,43%**, dengan prosedur pemilihan kandidat yang tidak sepenuhnya identik.
- Hasil tersebut **tidak boleh dianggap sebagai akurasi terhadap 401 label manual** karena 209 label belum direview. Dataset tanpa kelas Positif hanya mendukung klasifikasi **Negatif–Netral**.
- Script RegExp tidak otomatis melatih ulang model atau meningkatkan akurasi.

Detail evaluasi: `LAPORAN_AUDIT_DAN_OPTIMASI.md` dan `PENJELASAN_KODE.md`.

## 7. Catatan keamanan

Jangan menyertakan `state.json` (data sesi login X), kredensial, atau folder `.git` saat membagikan ZIP kerja. Jika data sesi pernah ter-commit, menghapus file dari folder kerja saja **tidak** menghapusnya dari riwayat Git; akses sesi terkait perlu dicabut dan riwayat diperiksa.
