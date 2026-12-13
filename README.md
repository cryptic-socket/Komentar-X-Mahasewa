
# Komentar-X-Mahasewa

**Analisis sentimen komentar pengguna X mengenai dugaan mahasiswa dibayar untuk mendukung pemerintah, menggunakan TF-IDF dan Logistic Regression.**

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Metode-TF--IDF%20%2B%20Logistic%20Regression-4C78A8)
![Workflow](https://img.shields.io/badge/Workflow-CRISP--DM-64748B)

Proyek UAS **Data Mining** ini mengolah komentar pada akun X **@txtruangpodcast** yang membahas isu demonstrasi mahasiswa. Analisis dilakukan melalui audit dan pembersihan data, *exploratory data analysis* (EDA), pemodelan klasifikasi sentimen, serta pemeriksaan kesalahan prediksi. Kelas sentimen yang digunakan adalah **Negatif** dan **Netral**.

> **Catatan:** Hasil analisis hanya menggambarkan sampel komentar yang dikumpulkan, bukan keseluruhan opini pengguna X. Label otomatis dan prediksi model masih dapat mengandung kesalahan.

## Daftar Isi

- [Pratinjau Hasil](#pratinjau-hasil)
- [Fitur Utama](#fitur-utama)
- [Teknologi](#teknologi)
- [Alur dan Struktur Proyek](#alur-dan-struktur-proyek)
- [Instalasi dan Konfigurasi](#instalasi-dan-konfigurasi)
- [Cara Penggunaan](#cara-penggunaan)
- [Hasil Eksperimen](#hasil-eksperimen)
- [Kontribusi Tim](#kontribusi-tim)
- [Batasan dan Lisensi](#batasan-dan-lisensi)

## Pratinjau Hasil

Proyek berbasis **command-line interface (CLI)**, sehingga demo dilakukan melalui terminal. Berikut beberapa visualisasi hasil analisis yang dihasilkan program.

| Evaluasi model | Analisis bigram |
|:--:|:--:|
| ![Confusion matrix klasifikasi](hasil/grafik_03_confusion_matrix.png) | ![Bigram per kelas sentimen](uas/paket-2/outputs/figures/bigram_per_kelas.png) |
| **Confusion matrix** pada 80 data uji | **Frasa dua kata** yang sering muncul pada tiap kelas |

**Ringkasan kinerja model terpilih:**

| Metrik | Nilai |
|---|---:|
| Model | Logistic Regression |
| Representasi teks | TF-IDF unigram |
| Data unik untuk pemodelan | 397 komentar |
| Data latih / uji | 317 / 80 |
| Rata-rata macro F1 (5-fold CV, data latih) | 65,89% |
| **Accuracy data uji** | **73,75%** |
| **Macro F1 data uji** | **71,81%** |
| Prediksi benar / salah | 59 / 21 |

## Fitur Utama

- **Audit dan persiapan data:** memeriksa kualitas 442 komentar mentah, melakukan pembersihan berbasis *regular expression* (RegExp), serta memeriksa duplikasi dan noise seperti mention dan URL.
- **EDA dan analisis bahasa:** menampilkan distribusi kelas, statistik karakter dan kata, serta frekuensi *bigram* untuk sentimen Negatif dan Netral.
- **Klasifikasi sentimen:** membangun pipeline TF-IDF unigram dan membandingkan Logistic Regression, Linear SVM, Naive Bayes, serta Dummy Classifier menggunakan 5-fold cross-validation pada data latih.
- **Audit pipeline (Paket 1):** memeriksa integritas pemisahan data latih–uji, mengaudit potensi *data leakage*, serta menyediakan demo prediksi komentar.
- **Eksperimen penyaringan (Paket 3):** membandingkan performa dataset penuh dengan dataset yang disaring berdasarkan indikasi URL/spam.
- **Evaluasi kesalahan (Paket 4):** membandingkan hasil pada subset berlabel manual dan leksikon, membuat confusion matrix, serta mengelompokkan 21 kesalahan prediksi.
- **Satu pintu eksekusi:** menjalankan klasifikasi dan analisis Paket 2–4 melalui `src/program_integrasi.py`, sementara audit dan demo Paket 1 tersedia melalui opsi CLI.

## Teknologi

| Teknologi / Library | Kegunaan |
|---|---|
| Python 3 | Bahasa pemrograman utama |
| pandas, NumPy | Pengolahan dan analisis dataset |
| `re` (RegExp), Sastrawi | Pembersihan teks dan prapemrosesan pada modul terkait |
| scikit-learn | TF-IDF, pembagian data, pelatihan model, cross-validation, dan evaluasi |
| Matplotlib | Visualisasi hasil analisis |
| joblib | Penyimpanan serta pemuatan model terlatih |
| Git dan GitHub | Kolaborasi dan pengelolaan versi |

## Alur dan Struktur Proyek

Proses analisis mengikuti kerangka **CRISP-DM**: *Business Understanding → Data Understanding → Data Preparation → Modeling → Evaluation → Deployment* (penyimpanan model dan demo lokal).

```mermaid
flowchart LR
    A[442 komentar mentah] --> B[Audit dan pembersihan]
    B --> C[401 komentar berlabel]
    C --> D[397 komentar unik]
    D --> E[EDA dan bigram]
    D --> F[Split 317 latih / 80 uji]
    F --> G[TF-IDF + pemilihan model]
    G --> H[Evaluasi dan analisis kesalahan]
    H --> I[Model tersimpan dan demo CLI]
```

Struktur utama repository:

```text
Komentar-X-Mahasewa/
├── data/
│   ├── mentah/
│   │   └── dataset_komentar_x.csv
│   └── processed/
│       └── dataset_397_unik_untuk_model.csv
├── hasil_optimasi/
│   └── 01_dataset_401_label_gabungan.csv
├── hasil/                         # Metrik, prediksi, grafik, dan model hasil eksperimen
├── models/
│   └── logreg_tfidf_mahasewa.joblib
├── src/
│   └── program_integrasi.py      # Program utama terintegrasi
├── uas/
│   ├── paket-1/                   # Audit pipeline dan demo
│   ├── paket-2/                   # EDA, statistik linguistik, dan bigram
│   ├── paket-3/                   # Audit data mentah dan eksperimen URL/spam
│   └── paket-4/                   # Evaluasi sumber label dan error analysis
├── uas_eda_klasifikasi.py        # Pemodelan dan evaluasi baseline
└── README.md
```

Sebagian file dalam folder `hasil/`, `models/`, dan `uas/paket-*/outputs/` merupakan **keluaran yang dapat dibuat ulang** dengan menjalankan skrip terkait.

## Instalasi dan Konfigurasi

### 1. Persyaratan

- Python 3 dan `pip`
- Git (untuk mengunduh repository)
- Terminal seperti PowerShell, Command Prompt, atau terminal VS Code

### 2. Unduh repository

```powershell
git clone https://github.com/cryptic-socket/Komentar-X-Mahasewa.git
cd Komentar-X-Mahasewa
```

> Apabila versi integrasi terbaru belum digabungkan ke `main`, gunakan branch `feat/uas-integrasi` dengan `git switch feat/uas-integrasi`.

### 3. Buat virtual environment (disarankan)

**Windows PowerShell:**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install library

Jika repository memiliki `requirements.txt`, gunakan:

```powershell
python -m pip install -r requirements.txt
```

Jika belum tersedia, instal library utama yang digunakan proyek:

```powershell
python -m pip install pandas numpy scikit-learn matplotlib joblib Sastrawi
```

### 5. Konfigurasi data

Program diproses secara **lokal** dan tidak memerlukan API key maupun berkas `.env` untuk alur klasifikasi yang didokumentasikan di sini. Pastikan kedua input berikut tersedia pada lokasi relatif yang sesuai:

- `data/mentah/dataset_komentar_x.csv` — kumpulan komentar mentah.
- `hasil_optimasi/01_dataset_401_label_gabungan.csv` — data dengan label akhir untuk pemodelan.

Jalankan perintah dari **direktori utama repository**, bukan dari folder `src/` atau `uas/`. Program utama akan menghasilkan ulang data olahan, metrik evaluasi, dan model.

## Cara Penggunaan

### Menjalankan seluruh integrasi

```powershell
py src/program_integrasi.py
```

Perintah ini menjalankan empat tahap berturut-turut: **klasifikasi utama → EDA/bigram Paket 2 → audit/eksperimen Paket 3 → evaluasi Paket 4**.

### Menjalankan fitur tertentu

| Fitur | Perintah |
|---|---|
| Audit pipeline Paket 1 | `py src/program_integrasi.py --audit` |
| Analisis bigram Paket 2 | `py src/program_integrasi.py --bigram` |
| Audit dan eksperimen Paket 3 | `py src/program_integrasi.py --paket3` |
| Evaluasi dan error analysis Paket 4 | `py src/program_integrasi.py --paket4` |
| Prediksi komentar mentah | `py src/program_integrasi.py --prediksi "contoh komentar"` |
| Prediksi teks yang sudah diproses | `py src/program_integrasi.py --teks-siap "contoh teks bersih"` |

Contoh demo prediksi:

```powershell
py src/program_integrasi.py --prediksi "mahasiswa dari kampus mana?"
```

Demo memuat model yang tersimpan dalam `models/logreg_tfidf_mahasewa.joblib`. Jika model belum tersedia, jalankan program integrasi utama terlebih dahulu. **Label prediksi pada contoh tidak ditetapkan di README**, karena hasilnya harus berasal dari model yang dijalankan.

> **Catatan reproduksibilitas:** Angka evaluasi berasal dari model yang diuji pada 80 data terpisah. Model `.joblib` yang disimpan setelah eksperimen dapat dilatih ulang memakai seluruh 397 data unik untuk keperluan demo; hasil demo bukan pengukuran akurasi data uji yang baru.

## Hasil Eksperimen

### 1. Ringkasan data

| Tahap | Jumlah |
|---|---:|
| Komentar mentah | 442 |
| Komentar berlabel akhir | 401 |
| Label Negatif / Netral pada data berlabel | 248 / 153 |
| Label hasil tinjauan manual / leksikon | 192 / 209 |
| Data unik untuk model | 397 |
| Negatif / Netral pada data unik | 245 / 152 |

### 2. Perbandingan model

| Model | Rata-rata macro F1 (5-fold CV) |
|---|---:|
| **Logistic Regression** | **65,89%** |
| Linear SVM | 64,00% |
| Naive Bayes | 40,96% |
| Dummy Classifier (mayoritas) | 38,21% |

Pada 80 data uji, confusion matrix model terpilih adalah:

```text
                  Prediksi
                 Negatif  Netral
Aktual Negatif      40       9
Aktual Netral       12      19
```

### 3. Eksperimen tanpa URL/spam

| Skenario | Data unik | Accuracy uji | Macro F1 uji |
|---|---:|---:|---:|
| Dataset penuh | 397 | 73,75% | 71,81% |
| Dataset tersaring | 377 | 69,74% | 67,24% |

Penyaringan mengeluarkan **20 komentar** dari dataset model. Hasil ini tidak berarti penyaringan URL/spam selalu menurunkan kinerja, karena komposisi data evaluasi ikut berubah antar-skenario.

### 4. Evaluasi sumber label dan pola kesalahan

| Sumber label pada data uji | Jumlah | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Tinjauan manual tim | 40 | 77,50% | 43,66% |
| Leksikon otomatis | 40 | 70,00% | 68,00% |
| **Keseluruhan** | **80** | **73,75%** | **71,81%** |

Subset manual berisi **39 data Negatif dan 1 Netral**, sehingga macro F1 pada subset tersebut harus dibaca dengan mempertimbangkan ketimpangan kelas.

Dari **21 prediksi yang salah**, analisis Paket 4 mengidentifikasi:

- **7** dugaan kekeliruan label acuan berbasis leksikon;
- **7** sindiran atau sarkasme implisit;
- **4** komentar singkat atau ambigu;
- **2** bias kata topik atau negasi;
- **1** kosakata tidak dikenal atau kesalahan pengetikan.

Kategori *dugaan kekeliruan label* merupakan **temuan audit**, bukan bukti definitif bahwa label salah. Hasil terperinci tersimpan di `uas/paket-4/outputs/tables/`.


## Kontribusi Tim

Pengembangan dibagi menjadi empat paket agar setiap anggota dapat mengerjakan modul secara paralel sebelum diintegrasikan.

| Anggota | NPM | Paket | Tanggung Jawab |
|---|---|---|---|
| **Athifah Ari Ghumaisha** | 140810240004 | **Paket 1 dan Integrasi** | Audit pipeline, pemeriksaan data leakage, demo prediksi, dan integrasi seluruh modul ke program utama. |
| **Aisyah Zaimatun Nisa** | 140810240087 | **Paket 2** | EDA, analisis statistik linguistik, dan visualisasi bigram per kelas. |
| **Nena Haryadi Puspanegara** | 140810240034 | **Paket 3** | Audit kualitas data mentah dan eksperimen penyaringan URL/spam. |
| **Vivian Azarine Widyatna** | 140810240014 | **Paket 4** | Evaluasi berdasarkan sumber label serta analisis pola kesalahan prediksi. |


Pengelolaan dan pengujian akhir dilakukan melalui repository kelompok: [cryptic-socket/Komentar-X-Mahasewa](https://github.com/cryptic-socket/Komentar-X-Mahasewa).

## Batasan dan Lisensi

### Batasan penelitian

- Dataset akhir hanya memiliki kelas **Negatif** dan **Netral**; tidak ada kelas Positif.
- Sebanyak **209 label leksikon** belum seluruhnya diverifikasi manual.
- Evaluasi utama menggunakan **satu pembagian data latih–uji**, sehingga hasil pada pembagian lain dapat berbeda.
- Teks singkat, penggunaan bahasa tidak baku, sarkasme, serta negasi dapat menimbulkan kesalahan klasifikasi.
- Penggunaan ulang data komentar perlu memperhatikan privasi dan ketentuan platform sumber.

### Lisensi

Repository ini dikembangkan untuk **keperluan akademik**. **Lisensi open-source belum dicantumkan sebagai lisensi resmi proyek dalam README ini**, karena keberadaan dan jenis berkas `LICENSE` belum dikonfirmasi. Tanpa lisensi yang secara eksplisit mengizinkan penggunaan ulang, jangan menganggap kode maupun dataset bebas digunakan atau didistribusikan kembali.

Jika seluruh anggota menyepakati lisensi tertentu, tambahkan berkas `LICENSE` pada root repository dan perbarui bagian ini sesuai lisensi yang dipilih. Ketentuan penggunaan **kode** dan **dataset komentar** perlu dipertimbangkan secara terpisah.

---

**Proyek UAS Data Mining · 2026**  
Universitas Padjadjaran — Program Studi Teknik Informatika
