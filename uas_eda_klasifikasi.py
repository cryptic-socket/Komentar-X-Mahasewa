
#!/usr/bin/env python3
"""UAS Data Mining 2026 | EDA dan klasifikasi sentimen Mahasewa.

Jalankan:
    python uas_eda_klasifikasi.py

Coba prediksi:
    python uas_eda_klasifikasi.py --prediksi "contoh komentar"
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


# ============================================================
# KONFIGURASI
# ============================================================

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
HASIL = ROOT / "hasil"

LABELS = ["Negatif", "Netral"]
SEED = 2026

TEXT_COL = "Komentar_Final_AI"
TARGET_COL = "Label_Final"


# ============================================================
# 1. PEMBENTUKAN MODEL
# ============================================================

def make_model(algorithm: str) -> Pipeline:
    """TF-IDF dan klasifikasi dijalankan dalam satu pipeline."""

    models = {
        "Dummy_mayoritas": DummyClassifier(
            strategy="most_frequent"
        ),
        "Naive_Bayes": MultinomialNB(
            alpha=1.0
        ),
        "Logistic_Regression": LogisticRegression(
            C=0.3,
            class_weight="balanced",
            max_iter=2000,
            random_state=SEED,
        ),
        "Linear_SVM": LinearSVC(
            C=1.0,
            class_weight="balanced",
            random_state=SEED,
        ),
    }

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 1),
                sublinear_tf=True,
                lowercase=True,
            ),
        ),
        ("klasifikasi", models[algorithm]),
    ])


def json_dump(payload, path: Path):
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def save_bar_chart(labels, values, title, ylabel, path: Path):
    fig, ax = plt.subplots(figsize=(7, 4))

    bars = ax.bar(labels, values)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.bar_label(bars, fmt="%d", padding=3)
    ax.set_ylim(0, max(values) * 1.18)

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


# ============================================================
# 2. DATA UNDERSTANDING DAN EDA
# ============================================================

def eda(
    df_raw: pd.DataFrame,
    df_all: pd.DataFrame,
    df_unique: pd.DataFrame,
):
    counts = (
        df_all[TARGET_COL]
        .value_counts()
        .reindex(LABELS, fill_value=0)
    )

    n_words = (
        df_all["Komentar_Bersih"]
        .str.split()
        .str.len()
    )

    stats = {
        "jumlah_komentar_mentah": int(len(df_raw)),
        "kolom_dataset_mentah": list(df_raw.columns),
        "jumlah_dataset_berlabel_akhir": int(len(df_all)),
        "jumlah_teks_unik_untuk_model": int(len(df_unique)),
        "jumlah_duplikat_teks_dibuang": int(
            len(df_all) - len(df_unique)
        ),
        "distribusi_label_akhir": {
            k: int(v) for k, v in counts.items()
        },
        "distribusi_asal_label": {
            k: int(v)
            for k, v in df_all["Sumber_Label"].value_counts().items()
        },
        "rerata_panjang_komentar_kata": round(
            float(n_words.mean()), 2
        ),
        "median_panjang_komentar_kata": float(
            n_words.median()
        ),
        "min_panjang_komentar_kata": int(
            n_words.min()
        ),
        "maks_panjang_komentar_kata": int(
            n_words.max()
        ),
        "fitur_teks_model": TEXT_COL,
        "target_model": TARGET_COL,
    }

    json_dump(
        stats,
        HASIL / "00_ringkasan_data.json",
    )

    # Grafik distribusi label
    save_bar_chart(
        list(counts.index),
        list(counts.values),
        "Distribusi Label Akhir (401 Komentar)",
        "Jumlah komentar",
        HASIL / "grafik_01_label.png",
    )

    # Grafik distribusi panjang komentar
    fig, ax = plt.subplots(figsize=(7, 4))

    ax.hist(
        n_words,
        bins=20,
        edgecolor="white",
    )

    ax.set(
        xlabel="Jumlah kata per komentar",
        ylabel="Jumlah komentar",
        title="Distribusi Panjang Komentar Bersih",
    )

    fig.tight_layout()
    fig.savefig(
        HASIL / "grafik_02_panjang_komentar.png",
        dpi=180,
    )
    plt.close(fig)

    # Frekuensi kata
    freq = Counter()

    for text in df_all["Komentar_Bersih"]:
        freq.update(
            re.findall(r"\b\w+\b", text.lower())
        )

    pd.DataFrame(
        freq.most_common(25),
        columns=["Kata", "Frekuensi"],
    ).to_csv(
        HASIL / "01_frekuensi_kata_25_teratas.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return stats


# ============================================================
# 3. MODELING DAN EVALUATION
# ============================================================

def train_and_evaluate(
    df_unique: pd.DataFrame,
    stats: dict,
):
    # Membagi dataset menjadi training dan testing
    train, test = train_test_split(
        df_unique,
        test_size=0.20,
        random_state=SEED,
        stratify=df_unique[TARGET_COL],
    )

    x_train = train[TEXT_COL]
    y_train = train[TARGET_COL]

    x_test = test[TEXT_COL]
    y_test = test[TARGET_COL]

    # Cross-validation 5-fold
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    candidates = [
        "Dummy_mayoritas",
        "Naive_Bayes",
        "Logistic_Regression",
        "Linear_SVM",
    ]

    cv_rows = []

    for name in candidates:
        scores = cross_val_score(
            make_model(name),
            x_train,
            y_train,
            cv=cv,
            scoring="f1_macro",
            n_jobs=1,
        )

        cv_rows.append({
            "Model": name,
            "Rata_rata_CV_Macro_F1": float(np.mean(scores)),
            "Std_CV_Macro_F1": float(np.std(scores)),
        })

    cv_df = (
        pd.DataFrame(cv_rows)
        .sort_values(
            "Rata_rata_CV_Macro_F1",
            ascending=False,
        )
    )

    cv_df.to_csv(
        HASIL / "02_perbandingan_cross_validation.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Memilih model berdasarkan hasil CV data training
    eligible = cv_df.loc[
        cv_df["Model"] != "Dummy_mayoritas"
    ]

    selected = str(eligible.iloc[0]["Model"])

    metrics_rows = []
    predictions = {}

    # Melatih dan mengevaluasi semua model
    for name in candidates:
        model = make_model(name)

        model.fit(x_train, y_train)
        pred = model.predict(x_test)

        predictions[name] = pred

        metrics_rows.append({
            "Model": name,
            "Dipilih_menurut_CV": name == selected,
            "Akurasi_Test": accuracy_score(y_test, pred),
            "Macro_Precision": precision_score(
                y_test,
                pred,
                average="macro",
                zero_division=0,
            ),
            "Macro_Recall": recall_score(
                y_test,
                pred,
                average="macro",
                zero_division=0,
            ),
            "Macro_F1": f1_score(
                y_test,
                pred,
                average="macro",
                zero_division=0,
            ),
            "Balanced_Accuracy": balanced_accuracy_score(
                y_test,
                pred,
            ),
        })

    mdf = pd.DataFrame(metrics_rows)

    mdf.to_csv(
        HASIL / "03_perbandingan_model_test.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Evaluasi model yang terpilih
    selected_pred = predictions[selected]

    report = classification_report(
        y_test,
        selected_pred,
        labels=LABELS,
        output_dict=True,
        zero_division=0,
    )

    rows = []

    for label in LABELS:
        item = report[label]

        rows.append({
            "Label": label,
            "Precision": item["precision"],
            "Recall": item["recall"],
            "F1_Score": item["f1-score"],
            "Support": int(item["support"]),
        })

    macro = report["macro avg"]

    rows.append({
        "Label": "MACRO_AVG",
        "Precision": macro["precision"],
        "Recall": macro["recall"],
        "F1_Score": macro["f1-score"],
        "Support": len(test),
    })

    pd.DataFrame(rows).to_csv(
        HASIL / "04_precision_recall_f1_per_kelas.csv",
        index=False,
        encoding="utf-8-sig",
    )

    report_text = classification_report(
        y_test,
        selected_pred,
        labels=LABELS,
        zero_division=0,
    )

    (
        HASIL / "04_classification_report.txt"
    ).write_text(
        report_text,
        encoding="utf-8",
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        selected_pred,
        labels=LABELS,
    )

    pd.DataFrame(
        cm,
        index=[
            "Aktual_" + label for label in LABELS
        ],
        columns=[
            "Prediksi_" + label for label in LABELS
        ],
    ).to_csv(
        HASIL / "05_confusion_matrix.csv",
        encoding="utf-8-sig",
    )

    fig, ax = plt.subplots(figsize=(6, 4.8))

    im = ax.imshow(
        cm,
        cmap="Blues",
        vmin=0,
    )

    fig.colorbar(
        im,
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )

    ax.set_xticks(
        range(len(LABELS)),
        labels=LABELS,
    )

    ax.set_yticks(
        range(len(LABELS)),
        labels=LABELS,
    )

    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label aktual")
    ax.set_title(f"Confusion Matrix: {selected}")

    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if cm[i, j] > cm.max() / 2
                    else "black"
                ),
            )

    fig.tight_layout()
    fig.savefig(
        HASIL / "grafik_03_confusion_matrix.png",
        dpi=180,
    )
    plt.close(fig)

    # Menyimpan prediksi data testing
    test_out = test[
        [
            "ID_Baris",
            "Komentar_Bersih",
            TEXT_COL,
            TARGET_COL,
            "Sumber_Label",
        ]
    ].copy()

    test_out["Prediksi"] = selected_pred

    test_out["Benar"] = (
        test_out["Prediksi"] == test_out[TARGET_COL]
    )

    test_out.to_csv(
        HASIL / "06_prediksi_data_test.csv",
        index=False,
        encoding="utf-8-sig",
    )

    test_out.loc[
        ~test_out["Benar"]
    ].to_csv(
        HASIL / "07_komentar_salah_prediksi.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Model akhir untuk mencoba prediksi komentar baru
    # Dilatih pada seluruh 399 data setelah evaluasi selesai
    final_model = make_model(selected)

    final_model.fit(
        df_unique[TEXT_COL],
        df_unique[TARGET_COL],
    )

    joblib.dump(
        final_model,
        HASIL / "08_model_akhir.joblib",
    )

    selected_metrics = next(
        row
        for row in metrics_rows
        if row["Model"] == selected
    )

    cv_selected = next(
        row
        for row in cv_rows
        if row["Model"] == selected
    )

    out = {
        "model_terpilih": selected,
        "ekstraksi_fitur": (
            "TF-IDF unigram, sublinear_tf=True"
        ),
        "dimensi_embedding": (
            "Tidak digunakan (Word2Vec tidak diwajibkan dalam UAS)"
        ),
        "pemilihan_model_berdasarkan": (
            "rata-rata 5-fold CV macro-F1 pada train saja"
        ),
        "cv_macro_f1": round(
            cv_selected["Rata_rata_CV_Macro_F1"], 6
        ),
        "seed": SEED,
        "jumlah_train": int(len(train)),
        "jumlah_test": int(len(test)),
        "akurasi_test": round(
            selected_metrics["Akurasi_Test"], 6
        ),
        "macro_precision_test": round(
            selected_metrics["Macro_Precision"], 6
        ),
        "macro_recall_test": round(
            selected_metrics["Macro_Recall"], 6
        ),
        "macro_f1_test": round(
            selected_metrics["Macro_F1"], 6
        ),
        "confusion_matrix": cm.tolist(),
        "label_order": LABELS,
        "jumlah_data": stats,
        "keterbatasan": [
            "209 dari 401 label akhir berasal dari leksikon dan belum diaudit manual.",
            "192 komentar direview secara terarah, bukan sampel acak.",
            "Kelas Positif tidak ada pada label akhir.",
            "Data pernah dieksplorasi pada eksperimen sebelumnya.",
            "Hasil tidak membuktikan kebenaran dugaan dalam komentar.",
        ],
    }

    json_dump(
        out,
        HASIL / "09_ringkasan_hasil_eksperimen.json",
    )

    # Ringkasan untuk laporan
    text = f"""
RINGKASAN HASIL UAS DATA MINING - MAHASEWA

Model terpilih  : {selected}
Fitur           : TF-IDF unigram
Kolom teks      : {TEXT_COL}
Target          : {TARGET_COL}
Pemilihan model : 5-fold CV pada data training

Data mentah     : {stats['jumlah_komentar_mentah']}
Data berlabel   : {stats['jumlah_dataset_berlabel_akhir']}
Data unik       : {len(df_unique)}
Train / Test    : {len(train)} / {len(test)}

CV Macro F1     : {out['cv_macro_f1']:.4f}
Accuracy Test   : {out['akurasi_test']:.4f}
Precision Macro : {out['macro_precision_test']:.4f}
Recall Macro    : {out['macro_recall_test']:.4f}
F1 Macro        : {out['macro_f1_test']:.4f}

Confusion Matrix (Negatif, Netral):
{cm}

KETERBATASAN:
- 209 label lexicon belum direview manual.
- Tidak terdapat kelas Positif pada dataset akhir.
- Hasil test berasal dari satu pembagian data.
- Model akhir dilatih ulang menggunakan 399 data setelah evaluasi.
"""

    (
        HASIL / "10_ringkasan_untuk_laporan.txt"
    ).write_text(
        text,
        encoding="utf-8",
    )

    print(text)

    print("\nPERBANDINGAN CROSS-VALIDATION:")
    print(
        cv_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nEVALUASI PER KELAS:")
    print(
        pd.DataFrame(rows).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    return out


# ============================================================
# 4. PROGRAM UTAMA
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="UAS EDA + klasifikasi sentimen Mahasewa"
    )

    parser.add_argument(
        "--prediksi",
        type=str,
        help="Prediksi komentar dengan model akhir tersimpan",
    )

    args = parser.parse_args()

    HASIL.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Mode prediksi
    if args.prediksi:
        path = HASIL / "08_model_akhir.joblib"

        if not path.exists():
            parser.error(
                "Model belum dibuat. Jalankan "
                "python uas_eda_klasifikasi.py terlebih dahulu."
            )

        # Hanya buka model yang dibuat sendiri
        model = joblib.load(path)

        label = model.predict(
            [args.prediksi]
        )[0]

        print("Komentar :", args.prediksi)
        print("Prediksi :", label)
        print(
            "Catatan  : prediksi model, "
            "bukan fakta yang terverifikasi."
        )
        return

    # ========================================================
    # MENCARI DATASET SECARA OTOMATIS
    # ========================================================

    raw_candidates = [
        DATA / "dataset_komentar_x.csv",
        ROOT / "dataset_komentar_x.csv",
        ROOT / "data" / "mentah" / "dataset_komentar_x.csv",
    ]

    final_candidates = [
        DATA / "dataset_401_label_gabungan.csv",
        ROOT / "hasil_optimasi_model" / "dataset_401_label_gabungan.csv",
        ROOT / "hasil_optimasi" / "01_dataset_401_label_gabungan.csv",
        ROOT / "hasil_optimasi_model_v2" / "02_dataset_401_label_revisi.csv",
    ]

    raw_path = next(
        (p for p in raw_candidates if p.is_file()),
        None,
    )

    final_path = next(
        (p for p in final_candidates if p.is_file()),
        None,
    )

    if raw_path is None or final_path is None:
        message = (
            "Dataset yang diperlukan tidak ditemukan.\n"
            "Dataset mentah dicari di:\n  "
            + "\n  ".join(map(str, raw_candidates))
            + "\nDataset berlabel akhir dicari di:\n  "
            + "\n  ".join(map(str, final_candidates))
            + "\nPastikan hasil optimasi sentimen sudah dibuat."
        )

        parser.error(message)

    print(f"[DATA MENTAH] {raw_path}")
    print(f"[DATA MODEL]  {final_path}")

    # Membaca dataset
    df_raw = pd.read_csv(
        raw_path,
        encoding="utf-8-sig",
    )

    df = pd.read_csv(
        final_path,
        encoding="utf-8-sig",
    )

    required = [
        TEXT_COL,
        "Komentar_Bersih",
        TARGET_COL,
        "ID_Baris",
        "Sumber_Label",
    ]

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Kolom tidak ditemukan: {missing}"
        )

    # Menghapus baris yang tidak lengkap
    df = df.dropna(
        subset=[
            TEXT_COL,
            "Komentar_Bersih",
            TARGET_COL,
        ]
    ).copy()

    for col in [
        TEXT_COL,
        "Komentar_Bersih",
        TARGET_COL,
    ]:
        df[col] = (
            df[col]
            .astype(str)
            .str.strip()
        )

    if not set(df[TARGET_COL].unique()).issubset(
        set(LABELS)
    ):
        raise ValueError(
            "Label_Final mengandung kelas tidak dikenal."
        )

    
    # Deduplikasi berdasarkan teks bersih dan input model
    def kunci(teks):
        return (
            teks.astype(str)
            .str.casefold()
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

    df["__key_bersih"] = kunci(df["Komentar_Bersih"])
    df["__key_model"] = kunci(df[TEXT_COL])

    # Cegah penghapusan otomatis jika label bertentangan
    for col in ["__key_bersih", "__key_model"]:
        konflik = df.groupby(col)[TARGET_COL].nunique()

        if (konflik > 1).any():
            raise ValueError(
                f"Label bertentangan pada {col}. "
                "Perlu audit manual."
            )

    # Hapus duplikat bertahap
    df_unique = (
        df.drop_duplicates(
            subset="__key_bersih",
            keep="first"
        )
        .drop_duplicates(
            subset="__key_model",
            keep="first"
        )
        .drop(columns=["__key_bersih", "__key_model"])
    )

    df = df.drop(
        columns=["__key_bersih", "__key_model"]
    )

    if len(df) != 401 or len(df_unique) != 397:
        raise ValueError(
            f"Jumlah data tidak sesuai: "
            f"{len(df)} berlabel, "
            f"{len(df_unique)} unik."
        )

    # Simpan dataset unik untuk integrasi
    folder_processed = ROOT / "data" / "processed"
    folder_processed.mkdir(parents=True, exist_ok=True)

    lokasi_csv = (
        folder_processed / "dataset_397_unik_untuk_model.csv"
    )

    df_unique.to_csv(
        lokasi_csv,
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"[DATA MODEL] {len(df_unique)} komentar unik "
        f"disimpan di {lokasi_csv}"
    )

    # Menjalankan EDA
    stats = eda(
        df_raw,
        df,
        df_unique,
    )

    # Menjalankan klasifikasi dan evaluasi
    train_and_evaluate(
        df_unique,
        stats,
    )


if __name__ == "__main__":
    main()
