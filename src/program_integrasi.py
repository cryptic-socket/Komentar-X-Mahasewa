
"""Program integrasi UAS Data Mining Mahasewa."""

import argparse
import shutil
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
PAKET1 = ROOT / "uas" / "paket-1"
PAKET2 = ROOT / "uas" / "paket-2"

for folder in [ROOT, PAKET1, PAKET2]:
    sys.path.insert(0, str(folder))

from uas_eda_klasifikasi import main as jalankan_uas
from paket2_analisis_bigram import jalankan_analisis_bigram
from paket1_audit_demo import jalankan_audit
from preprocessing_demo import dari_komentar_mentah


DATA_UNIK = (
    ROOT / "data" / "processed"
    / "dataset_397_unik_untuk_model.csv"
)

MODEL_UAS = ROOT / "hasil" / "08_model_akhir.joblib"

MODEL_FINAL = (
    ROOT / "models" / "logreg_tfidf_mahasewa.joblib"
)


def perlu_file(lokasi):
    if not lokasi.is_file():
        raise SystemExit(
            f"File {lokasi.name} belum ada. "
            "Jalankan: py src/program.py"
        )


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
        hasil_prob = model.predict_proba([input_model])[0]

        print("\nProbabilitas:")
        for kelas, probabilitas in zip(
            model.classes_, hasil_prob
        ):
            print(
                f"{kelas}: {probabilitas * 100:.2f}%"
            )

    if not teks_siap:
        print(
            "\nCatatan: preprocessing otomatis belum "
            "sepenuhnya identik dengan data historis."
        )


def main():
    parser = argparse.ArgumentParser(
        description="Integrasi UAS Mahasewa"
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

    args = parser.parse_args()

    if args.prediksi is not None:
        demo(args.prediksi)

    elif args.teks_siap is not None:
        demo(args.teks_siap, teks_siap=True)

    elif args.audit:
        jalankan_audit()

    elif args.bigram:
        perlu_file(DATA_UNIK)
        jalankan_analisis_bigram(
            input_path=str(DATA_UNIK)
        )

    else:
        # Program UAS utama: EDA, modeling, evaluation
        jalankan_uas()

        # Simpan model final untuk integrasi
        perlu_file(MODEL_UAS)
        MODEL_FINAL.parent.mkdir(
            parents=True,
            exist_ok=True
        )
        shutil.copy2(MODEL_UAS, MODEL_FINAL)

        # Analisis bigram Paket 2 menggunakan 397 data
        jalankan_analisis_bigram(
            input_path=str(DATA_UNIK)
        )

        print("\n=== INTEGRASI SELESAI ===")
        print("Program UAS utama : SELESAI")
        print("EDA Paket 2       : SELESAI")
        print("Model tersimpan   :", MODEL_FINAL)
        print(
            "Audit Paket 1     : "
            "py src/program_integrasi.py --audit"   
        )


if __name__ == "__main__":
    main()
