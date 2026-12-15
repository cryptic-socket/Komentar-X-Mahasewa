"""
PAKET KERJA 4 - UAS Data Mining (Mahasewa)
Evaluasi Terpisah Berdasarkan Sumber Anotasi (Manual vs Leksikon)
dan Analisis Galat (Error Analysis) 21 prediksi keliru.

REVISI: memakai 397 data unik (deduplikasi dua tahap: Komentar_Bersih lalu
Komentar_Final_AI), sama dengan uas_eda_klasifikasi.py versi terbaru di main.

Cara menjalankan (dari folder utama repo):
    py uas/paket-4/paket4_evaluasi_sumber_error.py

Masukan:
    data/processed/dataset_397_unik_untuk_model.csv (kolom target: Label_Final)
    (cadangan: dataset 401 gabungan + deduplikasi dua tahap -> 397)
    data/raw/dataset_mentah_442.csv                  (untuk teks mentah)
    (cadangan: data/mentah/dataset_komentar_x.csv)

Keluaran (di uas/paket-4/outputs/):
    tables/evaluasi_manual_vs_lexicon.csv
    tables/error_analysis_<N>_salah.csv   (N = jumlah prediksi keliru, saat ini 21)
    tables/ringkasan_pola_kesalahan.csv
    figures/confusion_matrix_manual_vs_lexicon.png
    ringkasan_paket4.md   (bahan bab Evaluasi laporan)

Catatan metodologi:
- Konfigurasi model, SEED, deduplikasi dan pembagian 80:20 SAMA PERSIS
  dengan uas_eda_klasifikasi.py, sehingga 80 data uji dan 21 kesalahan
  yang dianalisis adalah data yang sama dengan hasil pengujian utama
  (Accuracy 73,75%, Macro F1 71,81%).
- TF-IDF ada di dalam Pipeline, jadi .fit() hanya pada 317 data latih
  dan .transform() pada 80 data uji (tidak ada kebocoran data).
- Skrip ini TIDAK menimpa hasil evaluasi model utama.
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib

# Gunakan backend "Agg" agar matplotlib bisa menyimpan gambar PNG tanpa membuka jendela GUI
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


# ============================================================
# KONFIGURASI (disamakan dengan uas_eda_klasifikasi.py)
# ============================================================

PAKET_DIR = Path(__file__).resolve().parent
ROOT = PAKET_DIR.parent.parent
OUT_TABLES = PAKET_DIR / "outputs" / "tables"
OUT_FIGURES = PAKET_DIR / "outputs" / "figures"

LABELS = ["Negatif", "Netral"]
SEED = 2026
TEXT_COL = "Komentar_Final_AI"
TARGET_COL = "Label_Final"

NAMA_SUMBER = {
    "Manual_tim": "Validasi manual tim",
    "Lexicon_belum_direview": "Leksikon (otomatis)",
}

# Nilai acuan = hasil uas_eda_klasifikasi.py (main, 397 data unik) untuk verifikasi otomatis
ACUAN = {
    "akurasi_total": 0.7375,
    "macro_f1_total": 0.7181,
    "jumlah_salah": 21,
}


def cari_file(kandidat, nama):
    for p in kandidat:
        if p.is_file():
            return p
    daftar = "\n  ".join(str(p) for p in kandidat)
    raise FileNotFoundError(f"{nama} tidak ditemukan. Dicari di:\n  {daftar}")


def make_model() -> Pipeline:
    """Model terpilih: TF-IDF unigram + Logistic Regression (C=0.3)."""
    # Pipeline menyatukan ekstraksi TF-IDF dan klasifikasi agar fit() tidak pernah menyentuh data test
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 1), sublinear_tf=True, lowercase=True)),
        # class_weight="balanced" memberi bobot lebih besar ke kelas minoritas (Netral)
        ("klasifikasi", LogisticRegression(
            C=0.3, class_weight="balanced", max_iter=2000, random_state=SEED,
        )),
    ])


# ============================================================
# 1. MEMBACA DATA (sama dengan program utama)
# ============================================================

def baca_data():
    # Prioritaskan dataset 397 unik jika sudah tersedia; jika tidak, pakai dataset 401 lalu deduplikasi
    path_397 = next((p for p in [
        ROOT / "data" / "processed" / "dataset_397_unik_untuk_model.csv",
        ROOT / "uas" / "paket-1" / "hasil" / "dataset_397_unik_untuk_model.csv",
    ] if p.is_file()), None)
    path_401 = path_397 or cari_file([
        ROOT / "data" / "processed" / "dataset_401_label_gabungan.csv",
        ROOT / "data" / "dataset_401_label_gabungan.csv",
        ROOT / "hasil_optimasi" / "01_dataset_401_label_gabungan.csv",
    ], "dataset_397_unik_untuk_model.csv / dataset_401_label_gabungan.csv")
    path_raw = cari_file([
        ROOT / "data" / "raw" / "dataset_mentah_442.csv",
        ROOT / "data" / "mentah" / "dataset_komentar_x.csv",
        ROOT / "data" / "dataset_komentar_x.csv",
    ], "dataset mentah 442")

    print(f"[DATA BERLABEL] {path_401.relative_to(ROOT)}")
    print(f"[DATA MENTAH]   {path_raw.relative_to(ROOT)}")

    df = pd.read_csv(path_401, encoding="utf-8-sig")
    raw = pd.read_csv(path_raw, encoding="utf-8-sig")

    df = df.dropna(subset=[TEXT_COL, "Komentar_Bersih", TARGET_COL]).copy()
    for col in [TEXT_COL, "Komentar_Bersih", TARGET_COL]:
        df[col] = df[col].astype(str).str.strip()

    # Pulihkan teks komentar asli sebelum dibersihkan agar analisis error lebih mudah dibaca manusia
    df["Teks_Mentah"] = pasangkan_teks_mentah(df, raw)

    # Deduplikasi dua tahap (sama dengan uas_eda_klasifikasi.py di main):
    # 1) teks Komentar_Bersih, 2) teks input model Komentar_Final_AI.
    # Jika input sudah dataset 397, langkah ini tidak mengubah apa pun.
    def kunci(teks):
        return teks.astype(str).str.casefold().str.replace(r"\s+", " ", regex=True).str.strip()

    df["__k1"] = kunci(df["Komentar_Bersih"])
    df["__k2"] = kunci(df[TEXT_COL])
    for col in ["__k1", "__k2"]:
        if (df.groupby(col)[TARGET_COL].nunique() > 1).any():
            raise ValueError(f"Label bertentangan pada {col}. Perlu audit manual.")
    df_unique = (
        df.drop_duplicates(subset="__k1", keep="first")
        .drop_duplicates(subset="__k2", keep="first")
        .drop(columns=["__k1", "__k2"])
    )

    if len(df_unique) != 397:
        raise ValueError(f"Jumlah data unik {len(df_unique)}, seharusnya 397. Periksa file input.")
    print(f"[DATA UNIK]     {len(df_unique)} komentar unik untuk pemodelan")
    return df_unique


def _kunci(teks):
    """Kunci pencocokan longgar: tanpa URL/mention/simbol, huruf berulang dirapatkan."""
    t = str(teks).lower()
    t = re.sub(r"http\S+|www\S+", "", t)
    t = re.sub(r"@\w+", "", t)
    t = re.sub(r"[^a-z0-9]", "", t)
    return re.sub(r"(.)\1+", r"\1", t)


def pasangkan_teks_mentah(df, raw):
    """
    Dataset 401 adalah subset berurutan dari 442 komentar mentah, tetapi
    tidak menyimpan teks aslinya. Teks mentah dipulihkan dengan mencocokkan
    kunci teks secara berurutan (maju) - hanya kecocokan persis yang diterima.
    """
    kunci_raw = [_kunci(x) for x in raw.iloc[:, 0]]
    # Pointer `pos` bergerak maju terus karena urutan komentar di 401 mengikuti urutan 442 data mentah
    hasil, pos = [], 0
    for teks in df["Komentar_Bersih"]:
        k = _kunci(teks)
        ketemu = None
        for j in range(pos, len(kunci_raw)):
            if kunci_raw[j] == k:
                ketemu = j
                break
        if ketemu is None:
            hasil.append("")
        else:
            hasil.append(str(raw.iloc[ketemu, 0]).replace("\n", " ").strip())
            pos = ketemu + 1
    n_cocok = sum(1 for h in hasil if h)
    print(f"[TEKS MENTAH]   {n_cocok}/{len(df)} komentar berhasil dipasangkan ke data mentah")
    return hasil


# ============================================================
# 2. MELATIH ULANG MODEL UTAMA (split identik)
# ============================================================

def latih_dan_prediksi(df_unique):
    # Bagi 397 data unik menjadi 317 latih dan 80 uji dengan split yang identik dengan model utama
    train, test = train_test_split(
        df_unique, test_size=0.20, random_state=SEED, stratify=df_unique[TARGET_COL],
    )
    model = make_model()
    model.fit(train[TEXT_COL], train[TARGET_COL])   # fit hanya pada 317 data latih

    # Simpan hasil prediksi, probabilitas masing-masing kelas, dan tanda benar/salah pada data uji
    test = test.copy()
    test["Prediksi"] = model.predict(test[TEXT_COL])
    proba = model.predict_proba(test[TEXT_COL])
    kelas = list(model.classes_)
    test["Prob_Negatif"] = proba[:, kelas.index("Negatif")]
    test["Prob_Netral"] = proba[:, kelas.index("Netral")]
    test["Benar"] = test["Prediksi"] == test[TARGET_COL]
    print(f"[SPLIT]         train={len(train)}  test={len(test)}")
    return model, train, test


# ============================================================
# 3. EVALUASI PER SUMBER ANOTASI
# ============================================================

def hitung_metrik(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    f1_kelas = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    return {
        "Jumlah_Data": len(y_true),
        "Aktual_Negatif": int((y_true == "Negatif").sum()),
        "Aktual_Netral": int((y_true == "Netral").sum()),
        "Prediksi_Benar": int((y_true == y_pred).sum()),
        "Prediksi_Salah": int((y_true != y_pred).sum()),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro_Precision": precision_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "Macro_Recall": recall_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "Macro_F1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, y_pred),
        "F1_Negatif": f1_kelas[0],
        "F1_Netral": f1_kelas[1],
        "TN_Neg_ke_Neg": int(cm[0, 0]),
        "Neg_salah_ke_Netral": int(cm[0, 1]),
        "Netral_salah_ke_Neg": int(cm[1, 0]),
        "Netral_ke_Netral": int(cm[1, 1]),
    }


def evaluasi_per_sumber(test):
    # Hitung metrik terpisah untuk komentar berlabel Manual_tim vs Lexicon_belum_direview, lalu totalnya
    baris = []
    for sumber in ["Manual_tim", "Lexicon_belum_direview"]:
        g = test[test["Sumber_Label"] == sumber]
        m = hitung_metrik(g[TARGET_COL].values, g["Prediksi"].values)
        baris.append({"Subset": NAMA_SUMBER[sumber], "Sumber_Label": sumber, **m})
    m = hitung_metrik(test[TARGET_COL].values, test["Prediksi"].values)
    baris.append({"Subset": "Total data uji", "Sumber_Label": "Semua", **m})

    hasil = pd.DataFrame(baris)
    # Tambahkan catatan interpretasi agar angka Macro F1 pada subset tidak seimbang tidak salah dibaca
    hasil["Catatan"] = ""
    man = hasil.iloc[0]
    if man["Aktual_Netral"] <= 2:
        hasil.loc[0, "Catatan"] = (
            f"Subset manual hanya memuat {man['Aktual_Netral']} data Netral, sehingga F1 Netral "
            "pada subset ini tidak stabil dan menurunkan Macro F1; Accuracy lebih dipengaruhi kelas Negatif."
        )
    hasil.loc[1, "Catatan"] = (
        "Label berasal dari leksikon otomatis yang belum direview manusia; sebagian kesalahan "
        "kemungkinan disebabkan label acuan yang keliru, bukan model."
    )
    hasil.loc[2, "Catatan"] = "Pengujian utama 80 data uji (acuan laporan)."
    return hasil


def gambar_confusion(test, path):
    # Gambar 3 heatmap confusion matrix berdampingan: Manual, Leksikon, dan Total (80 data uji)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), dpi=200)
    subsets = [
        ("Validasi manual tim", test[test["Sumber_Label"] == "Manual_tim"]),
        ("Leksikon (otomatis)", test[test["Sumber_Label"] == "Lexicon_belum_direview"]),
        ("Total data uji", test),
    ]
    for ax, (judul, g) in zip(axes, subsets):
        cm = confusion_matrix(g[TARGET_COL], g["Prediksi"], labels=LABELS)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.max(), 1))
        for i in range(2):
            for j in range(2):
                gelap = cm[i, j] > cm.max() * 0.55
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14,
                        color="white" if gelap else "#1F1F1F")
        acc = accuracy_score(g[TARGET_COL], g["Prediksi"])
        f1 = f1_score(g[TARGET_COL], g["Prediksi"], labels=LABELS, average="macro", zero_division=0)
        ax.set_title(f"{judul} (n={len(g)})\nAcc {acc:.2%} | Macro F1 {f1:.2%}", fontsize=10)
        ax.set_xticks([0, 1], LABELS)
        ax.set_yticks([0, 1], LABELS)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Label aktual (Label_Final)")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Confusion matrix per sumber anotasi - TF-IDF + Logistic Regression", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ============================================================
# 4. ANALISIS GALAT (ERROR ANALYSIS)
# ============================================================

# Indikator otomatis (RegExp terdokumentasi)
RE_KASAR = re.compile(
    r"\b(?:anjing|anjeng|anjir|anying|anyeng|ajg|bangsat|bgst|bngst|goblok|gblk|tolol|bego|bodoh|"
    r"bloon|sampah|badut|kontol|kntl|jelek|penjahat|jahat|bajingan|asu|babi|monyet|kampret)\b",
    flags=re.IGNORECASE,
)
RE_TAWA = re.compile(r"\b(?:a?w+k+(?:w+k+)*|(?:ha){2,}h?|(?:hi){2,}h?|(?:he){2,}h?|kocak|lol)\w*",
                     flags=re.IGNORECASE)
RE_NEGASI = re.compile(r"\b(?:tidak|tak|bukan|belum|jangan|nggak|ngga|gak|ga|gk|enggak|gada|gaada)\b",
                       flags=re.IGNORECASE)
RE_TANYA = re.compile(r"\b(?:apa|mana|berapa|brp|siapa|kenapa|ngapain|gimana|kok|ko)\b|\?",
                      flags=re.IGNORECASE)

# Klasifikasi pola kesalahan hasil pembacaan manual (anggota Paket 4)
# terhadap 21 komentar keliru pada split SEED=2026 (397 data unik). Kunci = ID_Baris.
POLA_MANUAL = {
    # --- Label leksikon Netral, padahal isinya ejekan/umpatan -> model menebak Negatif
    154: ("A. Dugaan label acuan keliru (leksikon)", "Ejekan 'muka penjahat' jelas bernada negatif; label leksikon Netral kemungkinan salah."),
    238: ("A. Dugaan label acuan keliru (leksikon)", "Mengandung umpatan 'anjeng' dan ejekan wajah; label Netral meragukan."),
    306: ("A. Dugaan label acuan keliru (leksikon)", "Ejekan penampilan 'muka kang parkir' + umpatan 'anjir'."),
    167: ("A. Dugaan label acuan keliru (leksikon)", "'mahasiswa kebon kacang' adalah ejekan; label Netral meragukan."),
    181: ("A. Dugaan label acuan keliru (leksikon)", "'mahasiswa abadi' bernada mengejek."),
    309: ("A. Dugaan label acuan keliru (leksikon)", "Bahasa Sunda berisi umpatan 'anyeng' dan ejekan rambut; leksikon tidak mengenali kata daerah."),
    110: ("A. Dugaan label acuan keliru (leksikon)", "Mengolok nama ('syukuhihihi parrah'); cenderung negatif."),
    # --- Sindiran / sarkasme tanpa kata negatif eksplisit -> model menebak Netral
    2:   ("B. Sindiran/sarkasme implisit", "Pujian 'lancar ngomongnya' dipakai sebagai sindiran; tidak ada kata negatif."),
    113: ("B. Sindiran/sarkasme implisit", "Pertanyaan menyindir soal SKS + tawa 'wkwk'; bentuk pertanyaan mirip komentar Netral."),
    100: ("B. Sindiran/sarkasme implisit", "Pertanyaan retoris 'hidupnya udah seenak apa'; nada sinis tanpa kata kasar."),
    83:  ("B. Sindiran/sarkasme implisit", "Menyindir peserta demo bayaran ('kumpul di korlap jam berapa pasti paham')."),
    81:  ("B. Sindiran/sarkasme implisit", "Kritik tidak langsung tentang demo pro-pemerintah, banyak salah ketik (beenrkan, peemrintah)."),
    67:  ("B. Sindiran/sarkasme implisit", "Ejekan penampilan dibungkus humor ('kocak', 'tukang telor gulung')."),
    # --- Kata kasar ada, tetapi kosakata tidak dikenal/typo
    240: ("C. Kosakata tidak dikenal / salah ketik", "Ada 'bangsat', tetapi bobotnya kalah oleh 'ngapain' dan 'demo'; 'ngebelapro' (ngebela/pro) tidak dikenal model."),
    # --- Komentar sangat pendek / ambigu tanpa konteks
    39:  ("D. Komentar pendek/ambigu tanpa konteks", "'orang spanyol' (plesetan 'separuh nyolong'?) - maknanya bergantung konteks video."),
    16:  ("D. Komentar pendek/ambigu tanpa konteks", "'play station indonesia' kemungkinan plesetan singkatan; ambigu."),
    43:  ("D. Komentar pendek/ambigu tanpa konteks", "Hanya satu kata 'sampah' (label Negatif sudah benar); bobot kata ini lemah sehingga prediksi ditentukan bias kelas (prob 0,51)."),
    356: ("D. Komentar pendek/ambigu tanpa konteks", "'ko bisa mau sihh' - heran, ambigu antara Netral dan Negatif."),
    # --- Kata topik / negasi bias ke kelas Negatif
    124: ("B. Sindiran/sarkasme implisit", "Pertanyaan menyindir soal almamater yang 'gak fitting'; nada mengejek tanpa kata kasar."),
    349: ("E. Bias kata topik/negasi", "Komentar panjang yang klarifikatif/berimbang, tetapi kata 'bayar' dan 'mahasiswa' (sering muncul di komentar Negatif) mendorong prediksi Negatif."),
    290: ("E. Bias kata topik/negasi", "Pertanyaan bahasa Jawa 'semester piro kira-kira'; kata 'mahasiswa' mendorong prediksi Negatif."),
}


def kontribusi_kata(model, teks, kelas_prediksi, top=3):
    """Kata yang paling mendorong model ke kelas prediksi (bobot LR x nilai TF-IDF)."""
    tfidf = model.named_steps["tfidf"]
    lr = model.named_steps["klasifikasi"]
    # Ubah satu teks menjadi vektor TF-IDF dan ambil indeks kata yang muncul (tidak nol)
    vec = tfidf.transform([teks])
    idx = vec.nonzero()[1]
    if len(idx) == 0:
        return "(tidak ada kata yang dikenal model)"
    vocab = tfidf.get_feature_names_out()
    coef = lr.coef_[0]  # positif -> kelas_[1] (Netral), negatif -> kelas_[0] (Negatif)
    # Kalikan arah (+1 atau -1) supaya nilai kontribusi positif selalu berarti mendorong ke kelas_prediksi
    arah = 1 if kelas_prediksi == lr.classes_[1] else -1
    skor = [(vocab[i], arah * coef[i] * vec[0, i]) for i in idx]
    skor = [s for s in sorted(skor, key=lambda x: -x[1]) if s[1] > 0][:top]
    return ", ".join(f"{w} ({v:+.2f})" for w, v in skor) if skor else "(didorong oleh intersep/bias kelas)"


def analisis_galat(model, train, test):
    # Ambil kosakata yang dikenal saat training untuk mendeteksi kata OOV (Out-Of-Vocabulary / tak dikenal)
    vocab_train = set(model.named_steps["tfidf"].get_feature_names_out())
    # Filter hanya baris data uji yang prediksinya salah
    salah = test[~test["Benar"]].copy()

    def oov(teks):
        # Hitung persentase kata dalam komentar yang tidak ada di kamus training
        kata = str(teks).split()
        if not kata:
            return 0.0
        return sum(1 for k in kata if k not in vocab_train) / len(kata)

    # Perkaya tabel kesalahan dengan tingkat keyakinan model, penanda RegExp, kata pendorong, & pola manual
    salah["Jenis_Kesalahan"] = salah[TARGET_COL] + " -> diprediksi " + salah["Prediksi"]
    salah["Keyakinan_Model"] = salah[["Prob_Negatif", "Prob_Netral"]].max(axis=1)
    salah["Ragu_ragu_(prob<0.60)"] = salah["Keyakinan_Model"] < 0.60
    salah["Jumlah_Kata"] = salah[TEXT_COL].str.split().str.len()
    salah["Proporsi_Kata_Tak_Dikenal"] = salah[TEXT_COL].apply(oov)
    salah["Ada_Kata_Kasar"] = salah["Komentar_Bersih"].str.contains(RE_KASAR)
    salah["Ada_Tawa/Humor"] = salah["Komentar_Bersih"].str.contains(RE_TAWA)
    salah["Ada_Negasi"] = salah["Komentar_Bersih"].str.contains(RE_NEGASI)
    salah["Bentuk_Pertanyaan"] = salah["Komentar_Bersih"].str.contains(RE_TANYA)
    salah["Kata_Pendorong_Prediksi"] = [
        kontribusi_kata(model, t, p) for t, p in zip(salah[TEXT_COL], salah["Prediksi"])
    ]
    salah["Pola_Kesalahan"] = salah["ID_Baris"].map(lambda i: POLA_MANUAL.get(int(i), ("Belum diklasifikasikan", ""))[0])
    salah["Penjelasan"] = salah["ID_Baris"].map(lambda i: POLA_MANUAL.get(int(i), ("", "Perlu dibaca manual"))[1])

    kolom = [
        "ID_Baris", "Teks_Mentah", "Komentar_Bersih", "Komentar_Final_AI",
        "Label_Final", "Sumber_Label", "Prediksi", "Jenis_Kesalahan",
        "Prob_Negatif", "Prob_Netral", "Keyakinan_Model", "Ragu_ragu_(prob<0.60)",
        "Jumlah_Kata", "Proporsi_Kata_Tak_Dikenal", "Ada_Kata_Kasar", "Ada_Tawa/Humor",
        "Ada_Negasi", "Bentuk_Pertanyaan", "Kata_Pendorong_Prediksi",
        "Pola_Kesalahan", "Penjelasan",
    ]
    salah = salah[kolom].sort_values(["Pola_Kesalahan", "Jenis_Kesalahan", "ID_Baris"])
    for c in ["Prob_Negatif", "Prob_Netral", "Keyakinan_Model", "Proporsi_Kata_Tak_Dikenal"]:
        salah[c] = salah[c].round(4)
    return salah


def ringkas_pola(salah):
    # Kelompokkan 21 komentar salah berdasarkan kategori Pola_Kesalahan (A..E) untuk tabel rekap
    r = (
        salah.groupby("Pola_Kesalahan")
        .agg(
            Jumlah=("ID_Baris", "size"),
            Netral_jadi_Negatif=("Jenis_Kesalahan", lambda s: (s == "Netral -> diprediksi Negatif").sum()),
            Negatif_jadi_Netral=("Jenis_Kesalahan", lambda s: (s == "Negatif -> diprediksi Netral").sum()),
            Dari_Manual=("Sumber_Label", lambda s: (s == "Manual_tim").sum()),
            Dari_Leksikon=("Sumber_Label", lambda s: (s == "Lexicon_belum_direview").sum()),
            Rata2_Keyakinan=("Keyakinan_Model", "mean"),
            Contoh_ID=("ID_Baris", lambda s: ", ".join(map(str, s))),
        )
        .reset_index()
    )
    r["Persen"] = (r["Jumlah"] / r["Jumlah"].sum() * 100).round(1)
    r["Rata2_Keyakinan"] = r["Rata2_Keyakinan"].round(3)
    return r


# ============================================================
# 5. RINGKASAN UNTUK LAPORAN
# ============================================================

def pct(x):
    return f"{x * 100:.2f}".replace(".", ",") + "%"


def tulis_ringkasan(ev, salah, pola, train, path):
    man, lex, tot = ev.iloc[0], ev.iloc[1], ev.iloc[2]
    n_net_neg = int((salah["Jenis_Kesalahan"] == "Netral -> diprediksi Negatif").sum())
    n_neg_net = int((salah["Jenis_Kesalahan"] == "Negatif -> diprediksi Netral").sum())
    lex_net_neg = int(((salah["Jenis_Kesalahan"] == "Netral -> diprediksi Negatif")
                       & (salah["Sumber_Label"] == "Lexicon_belum_direview")).sum())
    man_neg_net = int(((salah["Jenis_Kesalahan"] == "Negatif -> diprediksi Netral")
                       & (salah["Sumber_Label"] == "Manual_tim")).sum())
    n_tr = train[TARGET_COL].value_counts()
    keyakinan_maks = salah["Keyakinan_Model"].max()
    n_ragu = int((salah["Keyakinan_Model"] < 0.60).sum())

    baris_pola = "\n".join(
        f"| {r.Pola_Kesalahan} | {r.Jumlah} ({str(r.Persen).replace('.', ',')}%) | "
        f"{r.Netral_jadi_Negatif} | {r.Negatif_jadi_Netral} | {r.Contoh_ID} |"
        for r in pola.itertuples()
    )

    teks = f"""# Ringkasan Paket Kerja 4 - Evaluasi per Sumber Anotasi & Analisis Galat

Dihasilkan otomatis oleh `uas/paket-4/paket4_evaluasi_sumber_error.py`.
Model: TF-IDF unigram + Logistic Regression (C=0,3; class_weight=balanced), SEED 2026,
split 80:20 terstratifikasi (317 latih / 80 uji) dari 397 data unik - identik dengan pengujian utama.

## 1. Evaluasi per sumber anotasi (80 data uji)

| Subset | n | Negatif/Netral aktual | Accuracy | Macro F1 | F1 Negatif | F1 Netral |
|---|---|---|---|---|---|---|
| Validasi manual tim | {man.Jumlah_Data} | {man.Aktual_Negatif}/{man.Aktual_Netral} | {pct(man.Accuracy)} | {pct(man.Macro_F1)} | {pct(man.F1_Negatif)} | {pct(man.F1_Netral)} |
| Leksikon (otomatis) | {lex.Jumlah_Data} | {lex.Aktual_Negatif}/{lex.Aktual_Netral} | {pct(lex.Accuracy)} | {pct(lex.Macro_F1)} | {pct(lex.F1_Negatif)} | {pct(lex.F1_Netral)} |
| **Total** | {tot.Jumlah_Data} | {tot.Aktual_Negatif}/{tot.Aktual_Netral} | {pct(tot.Accuracy)} | {pct(tot.Macro_F1)} | {pct(tot.F1_Negatif)} | {pct(tot.F1_Netral)} |

**Cara membaca:**
- Subset manual memiliki Accuracy lebih tinggi ({pct(man.Accuracy)}) tetapi Macro F1 sangat rendah ({pct(man.Macro_F1)}).
  Penyebabnya distribusi kelas: dari {man.Jumlah_Data} data manual hanya {man.Aktual_Netral} yang Netral, dan data itu
  tidak terprediksi benar, sehingga F1 Netral = 0 dan Macro F1 (rata-rata dua kelas) jatuh. Accuracy di subset ini
  terutama mencerminkan kelas Negatif. Jadi angka Macro F1 subset manual **tidak boleh** dibaca sebagai "model buruk
  pada data manual" - jumlah Netral terlalu sedikit untuk diukur.
- Subset leksikon didominasi kelas Netral ({lex.Aktual_Netral} dari {lex.Jumlah_Data}). Accuracy lebih rendah ({pct(lex.Accuracy)}),
  dan sebagian besar kesalahannya adalah komentar berlabel Netral yang diprediksi Negatif (lihat bagian 2).
- Perbedaan ini menunjukkan bahwa **komposisi sumber label memengaruhi hasil evaluasi**: label manual condong ke Negatif
  karena 192 data manual dipilih berdasarkan prioritas audit (tidak acak), sedangkan label leksikon condong ke Netral.

## 2. Analisis {len(salah)} prediksi keliru

Total kesalahan: **{len(salah)}** dari 80 ({n_net_neg} Netral -> Negatif, {n_neg_net} Negatif -> Netral).
- {lex_net_neg} dari {n_net_neg} kesalahan "Netral -> Negatif" berasal dari label **leksikon**.
- {man_neg_net} dari {n_neg_net} kesalahan "Negatif -> Netral" berasal dari label **manual tim**.
- {n_ragu} dari {len(salah)} kesalahan terjadi saat model **ragu-ragu** (probabilitas kelas terpilih < 0,60;
  tertinggi {str(round(keyakinan_maks, 3)).replace('.', ',')}). Artinya model tidak "yakin salah" - kesalahan terkonsentrasi
  pada komentar di dekat batas keputusan.

| Pola kesalahan | Jumlah | Netral->Negatif | Negatif->Netral | ID_Baris |
|---|---|---|---|---|
{baris_pola}

Rincian per komentar (teks mentah, probabilitas, kata pendorong prediksi, penjelasan) ada di
`outputs/tables/error_analysis_{len(salah)}_salah.csv`.

## 3. Mengapa F1 Netral ({pct(tot.F1_Netral)}) lebih rendah daripada F1 Negatif ({pct(tot.F1_Negatif)})?

1. **Ketidakseimbangan kelas.** Data latih berisi {n_tr.get('Negatif', 0)} Negatif vs {n_tr.get('Netral', 0)} Netral, sehingga model
   punya lebih banyak contoh kosakata Negatif. Walaupun `class_weight="balanced"` sudah menyeimbangkan bobot kelas,
   variasi kosakata Netral yang dipelajari tetap lebih sedikit, sehingga kelas minoritas umumnya mendapat F1 lebih rendah.
2. **Recall Netral rendah karena {n_net_neg} komentar Netral diprediksi Negatif.** Sebagian besar komentar ini berlabel leksikon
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
"""
    path.write_text(teks, encoding="utf-8")


# ============================================================
# PROGRAM UTAMA
# ============================================================

def verifikasi(ev, salah):
    # Pastikan hasil Paket 4 konsisten dengan angka evaluasi utama (73,75% Accuracy, 71,81% Macro F1, 21 salah)
    tot = ev.iloc[2]
    ok = (
        abs(tot.Accuracy - ACUAN["akurasi_total"]) < 0.001
        and abs(tot.Macro_F1 - ACUAN["macro_f1_total"]) < 0.001
        and len(salah) == ACUAN["jumlah_salah"]
    )
    if ok:
        print("[VERIFIKASI]   OK - sama dengan uas_eda_klasifikasi.py (73,75% / 71,81% / 21 salah)")
    else:
        print("[VERIFIKASI]   PERINGATAN - angka berbeda dari uas_eda_klasifikasi.py. Periksa dataset/versi library.")


def main():
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_FIGURES.mkdir(parents=True, exist_ok=True)

    df_unique = baca_data()
    model, train, test = latih_dan_prediksi(df_unique)

    ev = evaluasi_per_sumber(test)
    ev_simpan = ev.copy()
    for c in ["Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1", "Balanced_Accuracy", "F1_Negatif", "F1_Netral"]:
        ev_simpan[c] = ev_simpan[c].round(4)
    ev_simpan.to_csv(OUT_TABLES / "evaluasi_manual_vs_lexicon.csv", index=False, encoding="utf-8-sig")

    salah = analisis_galat(model, train, test)
    salah.to_csv(OUT_TABLES / f"error_analysis_{len(salah)}_salah.csv", index=False, encoding="utf-8-sig")

    pola = ringkas_pola(salah)
    pola.to_csv(OUT_TABLES / "ringkasan_pola_kesalahan.csv", index=False, encoding="utf-8-sig")

    gambar_confusion(test, OUT_FIGURES / "confusion_matrix_manual_vs_lexicon.png")
    tulis_ringkasan(ev, salah, pola, train, PAKET_DIR / "ringkasan_paket4.md")

    print()
    print(ev[["Subset", "Jumlah_Data", "Aktual_Negatif", "Aktual_Netral", "Accuracy", "Macro_F1"]].to_string(index=False))
    print()
    print(pola[["Pola_Kesalahan", "Jumlah", "Persen"]].to_string(index=False))
    print()
    verifikasi(ev, salah)
    print(f"[SELESAI]       Keluaran tersimpan di {PAKET_DIR.relative_to(ROOT)}/outputs dan ringkasan_paket4.md")


if __name__ == "__main__":
    main()
