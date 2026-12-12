
"""
PAKET 1 - UAS DATA MINING MAHASEWA
Audit Data Leakage, Pipeline TF-IDF, dan Demo Klasifikasi.

Program ini terpisah dari uas_eda_klasifikasi.py.

Jalankan audit:
    python paket_1/paket1_audit_demo.py

Demo prediksi:
    python paket_1/paket1_audit_demo.py --prediksi "contoh komentar"

Salin model untuk pengumpulan:
    python paket_1/paket1_audit_demo.py --salin-model
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split


# =========================================================
# 1. KONFIGURASI FOLDER
# =========================================================

ROOT = Path(__file__).resolve().parents[2]
FOLDER_PAKET = Path(__file__).resolve().parent

HASIL = FOLDER_PAKET / "hasil"
HASIL.mkdir(parents=True, exist_ok=True)

MODEL_PATH = HASIL / "model_lolos_audit.joblib"

DATA_CANDIDATES = [
    ROOT / "data" / "processed" / "dataset_401_label_gabungan.csv",
    ROOT / "data" / "dataset_401_label_gabungan.csv",
    ROOT / "hasil_optimasi" / "01_dataset_401_label_gabungan.csv",
    ROOT / "hasil_optimasi_model" / "dataset_401_label_gabungan.csv",
]

# Mengambil konfigurasi model langsung dari kode UAS.
# Dengan demikian, kita tidak membuat model dengan
# parameter berbeda dari eksperimen utama.
sys.path.insert(0, str(ROOT))

try:
    from uas_eda_klasifikasi import make_model, TEXT_COL, TARGET_COL, SEED
except ImportError as exc:
    raise SystemExit(
        "Tidak bisa mengimpor uas_eda_klasifikasi.py. "
        "Pastikan file tersebut berada di folder utama proyek."
    ) from exc


# =========================================================
# 2. FUNGSI BANTUAN
# =========================================================

def normalisasi(teks):
    """Menyamakan huruf kapital dan spasi."""
    return re.sub(
        r"\s+",
        " ",
        str(teks).strip().lower()
    )


def cari_dataset():
    for path in DATA_CANDIDATES:
        if path.is_file():
            return path

    raise FileNotFoundError(
        "Dataset berlabel akhir tidak ditemukan.\n"
        "Lokasi yang diperiksa:\n"
        + "\n".join(str(p) for p in DATA_CANDIDATES)
    )


def baca_dataset():
    path = cari_dataset()

    df = pd.read_csv(path, encoding="utf-8-sig")

    kolom_wajib = [
        "Komentar_Bersih",
        TEXT_COL,
        TARGET_COL,
    ]

    hilang = [
        kolom for kolom in kolom_wajib
        if kolom not in df.columns
    ]

    if hilang:
        raise ValueError(
            f"Kolom dataset tidak ditemukan: {hilang}"
        )

    df = df.dropna(subset=kolom_wajib).copy()

    for kolom in kolom_wajib:
        df[kolom] = df[kolom].astype(str).str.strip()

    df["Kunci_Teks"] = (
        df["Komentar_Bersih"]
        .map(normalisasi)
    )

    # Pastikan komentar identik tidak memiliki label berbeda.
    konflik = (
        df.groupby("Kunci_Teks")[TARGET_COL]
        .nunique()
    )

    if (konflik > 1).any():
        raise ValueError(
            "Ditemukan komentar sama dengan label berbeda. "
            "Perlu audit label sebelum pemodelan."
        )

    
    # Audit duplikasi pada teks yang dipakai model
    df["Kunci_Model"] = df[TEXT_COL].map(normalisasi)

    konflik_model = (
        df.groupby("Kunci_Model")[TARGET_COL]
        .nunique()
    )

    if (konflik_model > 1).any():
        raise ValueError(
            "Teks input model sama tetapi label berbeda. "
            "Perlu pemeriksaan manual."
        )

    jumlah_awal = len(df)

    # Hapus duplikat teks bersih
    df = df.drop_duplicates(
        subset="Kunci_Teks",
        keep="first",
    )

    # Hapus duplikat teks yang benar-benar digunakan model
    df = df.drop_duplicates(
        subset="Kunci_Model",
        keep="first",
    )

    df = df.drop(
        columns=["Kunci_Teks", "Kunci_Model"]
    )


    print("\n=== DATASET MAHASEWA ===")
    print("Sumber dataset :", path)
    print("Data awal      :", jumlah_awal)
    print("Data unik      :", len(df))
    print("Duplikat       :", jumlah_awal - len(df))
    print("Kolom teks     :", TEXT_COL)
    print("Kolom target   :", TARGET_COL)

    return df


# =========================================================
# 3. AUDIT DATA LEAKAGE
# =========================================================

def audit_data_leakage(train, test):
    """
    Memeriksa:
    1. Indeks train dan test.
    2. Kesamaan Komentar_Bersih.
    3. Kesamaan input model Komentar_Final_AI.
    """

    indeks_sama = set(train.index) & set(test.index)

    train_bersih = set(
        train["Komentar_Bersih"].map(normalisasi)
    )
    test_bersih = set(
        test["Komentar_Bersih"].map(normalisasi)
    )

    train_model = set(
        train[TEXT_COL].map(normalisasi)
    )
    test_model = set(
        test[TEXT_COL].map(normalisasi)
    )

    overlap_bersih = sorted(
        train_bersih & test_bersih
    )

    overlap_model = sorted(
        train_model & test_model
    )

    print("\n=== AUDIT DATA LEAKAGE ===")
    print("Jumlah train           :", len(train))
    print("Jumlah test            :", len(test))
    print("Indeks sama            :", len(indeks_sama))
    print("Teks bersih sama       :", len(overlap_bersih))
    print("Teks input model sama  :", len(overlap_model))

    # Simpan detail untuk pemeriksaan jika ada overlap.
    rows = []

    for teks in overlap_bersih:
        rows.append({
            "Jenis": "Komentar_Bersih",
            "Teks": teks,
        })

    for teks in overlap_model:
        rows.append({
            "Jenis": TEXT_COL,
            "Teks": teks,
        })

    pd.DataFrame(
        rows,
        columns=["Jenis", "Teks"]
    ).to_csv(
        HASIL / "audit_overlap.csv",
        index=False,
        encoding="utf-8-sig",
    )

    aman = (
        len(indeks_sama) == 0
        and len(overlap_bersih) == 0
        and len(overlap_model) == 0
    )

    if aman:
        print("Status overlap         : LULUS")
    else:
        print("Status overlap         : PERLU PERBAIKAN")
        print(
            "Periksa audit_overlap.csv sebelum "
            "menganggap hasil evaluasi bebas leakage."
        )

    return aman


# =========================================================
# 4. AUDIT PIPELINE TF-IDF
# =========================================================

def audit_pipeline(train, test):
    """
    Melatih ulang model menggunakan data training saja.
    Memastikan TF-IDF berada dalam pipeline dan vocabulary
    berasal dari data training, bukan data testing.
    """

    print("\n=== AUDIT PIPELINE TF-IDF ===")

    x_train = train[TEXT_COL]
    y_train = train[TARGET_COL]

    x_test = test[TEXT_COL]
    y_test = test[TARGET_COL]

    model = make_model("Logistic_Regression")

    # Pipeline di-fit hanya pada training.
    model.fit(x_train, y_train)

    if "tfidf" not in model.named_steps:
        raise ValueError(
            "Tahap TF-IDF tidak ada dalam pipeline."
        )

    vectorizer = model.named_steps["tfidf"]

    # Verifikasi independen:
    # hasil TF-IDF pipeline harus sama dengan TF-IDF
    # yang di-fit hanya pada x_train.
    tfidf_pembanding = clone(vectorizer)
    tfidf_pembanding.fit(x_train)

    vocab_sama = (
        vectorizer.vocabulary_
        == tfidf_pembanding.vocabulary_
    )

    idf_sama = np.allclose(
        vectorizer.idf_,
        tfidf_pembanding.idf_,
    )

    # Cari token yang hanya muncul pada test.
    analyzer = vectorizer.build_analyzer()

    token_train = set()
    token_test = set()

    for teks in x_train:
        token_train.update(analyzer(teks))

    for teks in x_test:
        token_test.update(analyzer(teks))

    token_khusus_test = token_test - token_train

    token_test_masuk_vocab = (
        token_khusus_test
        & set(vectorizer.vocabulary_)
    )

    aman = (
        vocab_sama
        and idf_sama
        and len(token_test_masuk_vocab) == 0
    )

    print("TF-IDF dalam pipeline    : YA")
    print("Fitting pada training    : YA")
    print("Vocabulary sesuai train  :", vocab_sama)
    print("IDF sesuai train         :", idf_sama)
    print("Jumlah fitur TF-IDF      :", len(vectorizer.vocabulary_))
    print("Token khusus test        :", len(token_khusus_test))
    print("Token khusus test bocor  :", len(token_test_masuk_vocab))

    if aman:
        print("Status pipeline         : LULUS")
    else:
        print("Status pipeline         : PERLU PERBAIKAN")

    # Hasil pengujian ulang untuk pemeriksaan konsistensi.
    prediksi = model.predict(x_test)

    accuracy = accuracy_score(
        y_test,
        prediksi,
    )

    macro_f1 = f1_score(
        y_test,
        prediksi,
        average="macro",
        zero_division=0,
    )

    print("\n=== VERIFIKASI MODEL BASELINE ===")
    print(f"Accuracy : {accuracy * 100:.2f}%")
    print(f"Macro F1 : {macro_f1 * 100:.2f}%")

    return aman, accuracy, macro_f1


# =========================================================
# 5. JALANKAN AUDIT PAKET 1
# =========================================================


def jalankan_audit():
    df = baca_dataset()

    train, test = train_test_split(
        df,
        test_size=0.20,
        random_state=SEED,
        stratify=df[TARGET_COL],
    )

    aman_overlap = audit_data_leakage(
        train,
        test,
    )

    aman_pipeline, accuracy, macro_f1 = audit_pipeline(
        train,
        test,
    )

    status = (
        "LULUS"
        if aman_overlap and aman_pipeline
        else "PERLU PERBAIKAN"
    )

    # SIMPAN MODEL HANYA JIKA AUDIT LULUS
    if status == "LULUS":
        model_aman = make_model("Logistic_Regression")

        # Model untuk demo dilatih ulang dengan seluruh
        # data unik setelah evaluasi selesai.
        model_aman.fit(
            df[TEXT_COL],
            df[TARGET_COL],
        )

        joblib.dump(
            model_aman,
            MODEL_PATH,
        )

        print("Model hasil audit disimpan:", MODEL_PATH)

    ringkasan = {
        "paket": "Paket 1 - Audit Pipeline dan Demo",
        "jumlah_data": int(len(df)),
        "jumlah_train": int(len(train)),
        "jumlah_test": int(len(test)),
        "model": "TF-IDF + Logistic Regression",
        "random_state": int(SEED),
        "audit_overlap_lulus": aman_overlap,
        "audit_tfidf_lulus": aman_pipeline,
        "accuracy_uji_ulang": float(accuracy),
        "macro_f1_uji_ulang": float(macro_f1),
        "status": status,
    }

    path = HASIL / "ringkasan_audit.json"

    path.write_text(
        json.dumps(
            ringkasan,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n=== HASIL AKHIR AUDIT PAKET 1 ===")
    print("Status :", status)
    print("Laporan:", path)


# =========================================================
# 6. DEMO PREDIKSI KOMENTAR
# =========================================================

def demo_prediksi(teks):
    """
    Memuat model hasil program UAS utama.

    Model tersebut sebelumnya dilatih ulang menggunakan
    semua 399 data unik setelah evaluasi selesai.
    """

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "Model belum ditemukan:\n"
            f"{MODEL_PATH}\n"
            "Jalankan python uas_eda_klasifikasi.py "
            "terlebih dahulu."
        )

    # Gunakan hanya file model buatan sendiri yang tepercaya.
    model = joblib.load(MODEL_PATH)

    data = [teks]

    hasil = model.predict(data)[0]

    print("\n=== DEMO KLASIFIKASI MAHASEWA ===")
    print("Komentar :", teks)
    print("Prediksi :", hasil)

    if hasattr(model, "predict_proba"):
        peluang = model.predict_proba(data)[0]

        print("\nProbabilitas menurut model:")

        for kelas, nilai in zip(
            model.classes_,
            peluang,
        ):
            print(f"{kelas}: {nilai * 100:.2f}%")
    else:
        print(
            "Model ini tidak menyediakan "
            "probabilitas prediksi."
        )

    print(
        "\nCatatan: probabilitas adalah estimasi model, "
        "bukan kepastian."
    )
    print(
        "Untuk prediksi yang konsisten, input baru "
        "sebaiknya diproses seperti Komentar_Final_AI."
    )


# =========================================================
# 7. EKSPOR MODEL UNTUK PENGUMPULAN
# =========================================================

def salin_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "Model UAS belum tersedia. "
            "Jalankan program UAS utama dahulu."
        )

    model = joblib.load(MODEL_PATH)

    if not hasattr(model, "named_steps"):
        raise ValueError("File model bukan sklearn Pipeline.")

    estimator = model.named_steps.get("klasifikasi")

    if estimator is None or (
        estimator.__class__.__name__ != "LogisticRegression"
    ):
        raise ValueError(
            "Model tersimpan bukan Logistic Regression. "
            "Periksa hasil pemilihan model UAS."
        )

    folder = ROOT / "models"
    folder.mkdir(parents=True, exist_ok=True)

    tujuan = folder / "logreg_tfidf_mahasewa.joblib"

    shutil.copy2(MODEL_PATH, tujuan)

    print("\nModel berhasil disalin ke:")
    print(tujuan)


# =========================================================
# 8. MAIN
# =========================================================

def main():
    parser = argparse.ArgumentParser(
        description="Paket 1 UAS Mahasewa"
    )

    parser.add_argument(
        "--prediksi",
        type=str,
        help="Masukkan komentar baru untuk diklasifikasi",
    )

    parser.add_argument(
        "--salin-model",
        action="store_true",
        help="Salin model UAS ke folder models/",
    )

    args = parser.parse_args()

    if args.prediksi is not None:
        if not args.prediksi.strip():
            parser.error("Komentar prediksi tidak boleh kosong.")

        demo_prediksi(args.prediksi)

    elif args.salin_model:
        salin_model()

    else:
        jalankan_audit()


if __name__ == "__main__":
    main()
