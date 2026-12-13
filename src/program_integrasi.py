
"""
PROGRAM INTEGRASI UAS DATA MINING - MAHASEWA

Fitur:
1. Klasifikasi sentimen TF-IDF + Logistic Regression
2. Audit pipeline dan demo prediksi (Paket 1)
3. Analisis EDA dan bigram (Paket 2)
4. Audit data mentah dan eksperimen spam (Paket 3)
5. Evaluasi sumber label dan error analysis (Paket 4)
"""

import argparse
import shutil
import sys
from pathlib import Path

import joblib


# ==================================================
# 1. KONFIGURASI FOLDER
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

PAKET1 = ROOT / "uas" / "paket-1"
PAKET2 = ROOT / "uas" / "paket-2"
PAKET3 = ROOT / "uas" / "paket-3"
PAKET4 = ROOT / "uas" / "paket-4"

# Agar modul dari setiap paket dapat diimport
for folder in [ROOT, PAKET1, PAKET2, PAKET3, PAKET4]:
    sys.path.insert(0, str(folder))


# ==================================================
# 2. IMPORT PROGRAM UTAMA DAN SEMUA PAKET
# ==================================================

# Program klasifikasi utama
from uas_eda_klasifikasi import main as jalankan_uas

# Paket 1: Audit dan demo
from paket1_audit_demo import jalankan_audit
from preprocessing_demo import dari_komentar_mentah

# Paket 2: EDA dan bigram
from paket2_analisis_bigram import jalankan_analisis_bigram

# Paket 3: Audit data mentah dan eksperimen spam
from audit_dan_experiment import main as jalankan_paket3

# Paket 4: Evaluasi manual vs lexicon dan error analysis
from paket4_evaluasi_sumber_error import main as jalankan_paket4


# ==================================================
# 3. LOKASI DATA DAN MODEL
# ==================================================

DATA_UNIK = (
    ROOT
    / "data"
    / "processed"
    / "dataset_397_unik_untuk_model.csv"
)

MODEL_UAS = (
    ROOT
    / "hasil"
    / "08_model_akhir.joblib"
)

MODEL_FINAL = (
    ROOT
    / "models"
    / "logreg_tfidf_mahasewa.joblib"
)


def perlu_file(lokasi):
    """Memeriksa apakah file yang diperlukan tersedia."""

    if not lokasi.is_file():
        raise SystemExit(
            f"\nFile belum ditemukan: {lokasi}\n"
            "Jalankan program integrasi utama terlebih dahulu:\n"
            "py src/program_integrasi.py"
        )


# ==================================================
# 4. DEMO PREDIKSI - PAKET 1
# ==================================================

def demo(teks, teks_siap=False):
    """Melakukan prediksi sentimen komentar."""

    perlu_file(MODEL_FINAL)

    if teks_siap:
        input_model = teks.strip().casefold()
    else:
        _, input_model = dari_komentar_mentah(teks)

    if not input_model:
        raise SystemExit(
            "Komentar kosong setelah preprocessing."
        )

    model = joblib.load(MODEL_FINAL)

    label = model.predict([input_model])[0]

    print("\n=== DEMO SENTIMEN MAHASEWA ===")
    print("Komentar    :", teks)
    print("Input model :", input_model)
    print("Prediksi    :", label)

    if hasattr(model, "predict_proba"):

        probabilitas = model.predict_proba(
            [input_model]
        )[0]

        print("\nProbabilitas per kelas:")

        for kelas, nilai in zip(
            model.classes_,
            probabilitas
        ):
            print(f"{kelas}: {nilai * 100:.2f}%")

    if not teks_siap:
        print(
            "\nCatatan: preprocessing otomatis belum "
            "sepenuhnya identik dengan data historis."
        )


# ==================================================
# 5. PROGRAM INTEGRASI UTAMA
# ==================================================

def jalankan_integrasi():

    print("\n=======================================")
    print("   INTEGRASI UAS DATA MINING MAHASEWA")
    print("=======================================")

    # ----------------------------------------------
    # TAHAP 1: KLASIFIKASI UTAMA
    # ----------------------------------------------

    print("\n[1/4] KLASIFIKASI UTAMA")
    print("-" * 45)

    jalankan_uas()

    # Salin model akhir ke folder models
    perlu_file(MODEL_UAS)

    MODEL_FINAL.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(
        MODEL_UAS,
        MODEL_FINAL
    )

    print("\nModel final disimpan:")
    print(MODEL_FINAL)

    # ----------------------------------------------
    # TAHAP 2: EDA DAN BIGRAM - PAKET 2
    # ----------------------------------------------

    print("\n[2/4] ANALISIS EDA DAN BIGRAM")
    print("-" * 45)

    perlu_file(DATA_UNIK)

    jalankan_analisis_bigram(
        input_path=str(DATA_UNIK)
    )

    # ----------------------------------------------
    # TAHAP 3: AUDIT DAN EKSPERIMEN - PAKET 3
    # ----------------------------------------------

    print("\n[3/4] AUDIT DATA DAN EKSPERIMEN SPAM")
    print("-" * 45)

    jalankan_paket3()

    # ----------------------------------------------
    # TAHAP 4: EVALUASI DAN ERROR ANALYSIS - PAKET 4
    # ----------------------------------------------

    print("\n[4/4] EVALUASI LABEL DAN ERROR ANALYSIS")
    print("-" * 45)

    jalankan_paket4()

    # ----------------------------------------------
    # RINGKASAN
    # ----------------------------------------------

    print("\n=======================================")
    print("          INTEGRASI SELESAI")
    print("=======================================")

    print("Klasifikasi utama : SELESAI")
    print("EDA Paket 2       : SELESAI")
    print("Audit Paket 3     : SELESAI")
    print("Evaluasi Paket 4  : SELESAI")

    print("\nModel final:")
    print(MODEL_FINAL)

    print(
        "\nUntuk menjalankan audit Paket 1:\n"
        "py src/program_integrasi.py --audit"
    )

    print(
        "\nUntuk demo prediksi:\n"
        'py src/program_integrasi.py --prediksi "contoh komentar"'
    )


# ==================================================
# 6. PILIHAN PERINTAH TERMINAL
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="Program Integrasi UAS Data Mining Mahasewa"
    )

    pilihan = parser.add_mutually_exclusive_group()

    # Demo komentar mentah
    pilihan.add_argument(
        "--prediksi",
        type=str,
        help="Prediksi komentar mentah"
    )

    # Demo komentar yang sudah diproses
    pilihan.add_argument(
        "--teks-siap",
        type=str,
        help="Prediksi teks yang sudah diproses"
    )

    # Paket 1
    pilihan.add_argument(
        "--audit",
        action="store_true",
        help="Jalankan audit pipeline Paket 1"
    )

    # Paket 2
    pilihan.add_argument(
        "--bigram",
        action="store_true",
        help="Jalankan analisis bigram Paket 2"
    )

    # Paket 3
    pilihan.add_argument(
        "--paket3",
        action="store_true",
        help="Jalankan audit dan eksperimen Paket 3"
    )

    # Paket 4
    pilihan.add_argument(
        "--paket4",
        action="store_true",
        help="Jalankan evaluasi dan error analysis Paket 4"
    )

    args = parser.parse_args()

    if args.prediksi is not None:

        demo(args.prediksi)

    elif args.teks_siap is not None:

        demo(
            args.teks_siap,
            teks_siap=True
        )

    elif args.audit:

        jalankan_audit()

    elif args.bigram:

        perlu_file(DATA_UNIK)

        jalankan_analisis_bigram(
            input_path=str(DATA_UNIK)
        )

    elif args.paket3:

        perlu_file(DATA_UNIK)

        jalankan_paket3()

    elif args.paket4:

        perlu_file(DATA_UNIK)

        jalankan_paket4()

    else:

        jalankan_integrasi()


# ==================================================
# 7. ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()
