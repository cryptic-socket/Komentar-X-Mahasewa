
"""Program integrasi UAS Data Mining Mahasewa."""

import argparse
import shutil
import sys
from pathlib import Path

import joblib


# ==================================================
# 1. KONFIGURASI FOLDER DAN MODUL
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

PAKET1 = ROOT / "uas" / "paket-1"
PAKET2 = ROOT / "uas" / "paket-2"
PAKET3 = ROOT / "uas" / "paket-3"

for folder in [ROOT, PAKET1, PAKET2, PAKET3]:
    sys.path.insert(0, str(folder))

from uas_eda_klasifikasi import main as jalankan_uas
from paket1_audit_demo import jalankan_audit
from preprocessing_demo import dari_komentar_mentah
from paket2_analisis_bigram import jalankan_analisis_bigram
from audit_dan_experiment import main as jalankan_paket3


# ==================================================
# 2. LOKASI DATA DAN MODEL
# ==================================================

DATA_UNIK = (
    ROOT / "data" / "processed"
    / "dataset_397_unik_untuk_model.csv"
)

MODEL_UAS = ROOT / "hasil" / "08_model_akhir.joblib"

MODEL_FINAL = (
    ROOT / "models"
    / "logreg_tfidf_mahasewa.joblib"
)


def perlu_file(lokasi):
    if not lokasi.is_file():
        raise SystemExit(
            f"File belum ditemukan: {lokasi}\n"
            "Jalankan: py src/program_integrasi.py"
        )


# ==================================================
# 3. DEMO PREDIKSI (PAKET 1)
# ==================================================

def demo(teks, teks_siap=False):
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
        hasil_prob = model.predict_proba(
            [input_model]
        )[0]

        print("\nProbabilitas:")

        for kelas, probabilitas in zip(
            model.classes_,
            hasil_prob
        ):
            print(
                f"{kelas}: {probabilitas * 100:.2f}%"
            )

    if not teks_siap:
        print(
            "\nCatatan: preprocessing otomatis belum "
            "sepenuhnya identik dengan data historis."
        )


# ==================================================
# 4. PROGRAM INTEGRASI
# ==================================================

def jalankan_integrasi():
    print("\n=== MULAI INTEGRASI UAS MAHASEWA ===")

    # 1. Klasifikasi utama
    print("\n[1/3] KLASIFIKASI UTAMA")

    jalankan_uas()

    # Simpan model akhir untuk demo
    perlu_file(MODEL_UAS)

    MODEL_FINAL.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(
        MODEL_UAS,
        MODEL_FINAL
    )

    print("Model final disimpan:", MODEL_FINAL)

    # 2. EDA dan bigram Paket 2
    print("\n[2/3] ANALISIS EDA PAKET 2")

    perlu_file(DATA_UNIK)

    jalankan_analisis_bigram(
        input_path=str(DATA_UNIK)
    )

    # 3. Audit data mentah dan eksperimen Paket 3
    print("\n[3/3] AUDIT DAN EKSPERIMEN PAKET 3")

    jalankan_paket3()

    print("\n=== INTEGRASI SELESAI ===")
    print("Klasifikasi utama : SELESAI")
    print("EDA Paket 2       : SELESAI")
    print("Audit Paket 3     : SELESAI")
    print("Model final       :", MODEL_FINAL)
    print(
        "\nAudit Paket 1 dapat dijalankan dengan:\n"
        "py src/program_integrasi.py --audit"
    )


# ==================================================
# 5. PILIHAN PERINTAH TERMINAL
# ==================================================

def main():
    parser = argparse.ArgumentParser(
        description="Integrasi UAS Data Mining Mahasewa"
    )

    pilihan = parser.add_mutually_exclusive_group()

    pilihan.add_argument(
        "--prediksi",
        type=str,
        help="Prediksi komentar mentah"
    )

    pilihan.add_argument(
        "--teks-siap",
        type=str,
        help="Prediksi teks yang sudah diproses"
    )

    pilihan.add_argument(
        "--audit",
        action="store_true",
        help="Jalankan audit Paket 1"
    )

    pilihan.add_argument(
        "--bigram",
        action="store_true",
        help="Jalankan analisis Paket 2"
    )

    pilihan.add_argument(
        "--paket3",
        action="store_true",
        help="Jalankan audit dan eksperimen Paket 3"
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

    else:
        jalankan_integrasi()


if __name__ == "__main__":
    main()
