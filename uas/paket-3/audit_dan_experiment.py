#!/usr/bin/env python3
"""
PAKET 3 (Nena)
Audit Kualitas Data Mentah dan Eksperimen Pembanding
Penghapusan Komentar Mengandung URL / Indikasi Spam.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)


# 1. KONFIGURASI PATH DAN IMPOR PIPELINE UTAMA

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_TABLES = ROOT / "outputs" / "tables"

RAW_CANDIDATES = [
    ROOT / "data" / "raw" / "dataset_mentah_442.csv",
    ROOT / "data" / "mentah" / "dataset_komentar_x.csv",
    ROOT / "data" / "dataset_komentar_x.csv",
    ROOT / "dataset_komentar_x.csv",
]

LABELED_CANDIDATES = [
    ROOT / "data" / "processed" / "dataset_401_label_gabungan.csv",
    ROOT / "data" / "dataset_401_label_gabungan.csv",
    ROOT / "hasil_optimasi" / "01_dataset_401_label_gabungan.csv",
    ROOT / "hasil_optimasi_model" / "dataset_401_label_gabungan.csv",
]

sys.path.insert(0, str(ROOT))

try:
    from analisis_regex import RX, regex_clean_preview
    from uas_eda_klasifikasi import (
        LABELS,
        SEED,
        TARGET_COL,
        TEXT_COL,
        make_model,
    )
except ImportError as exc:
    raise SystemExit(
        "Gagal mengimpor modul dari folder utama proyek "
        "(analisis_regex.py / uas_eda_klasifikasi.py)."
    ) from exc


# 2. UTILITAS PEMBACAAN & NORMALISASI DATA
def cari_berkas(kandidat: list[Path], deskripsi: str) -> Path:
    """Mengembalikan path berkas pertama yang ditemukan."""
    for path in kandidat:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"{deskripsi} tidak ditemukan. Lokasi yang diperiksa:\n"
        + "\n".join(f"  - {p}" for p in kandidat)
    )


def normalisasi_spasi(teks: str) -> str:
    """Menyamakan huruf kecil dan merapikan spasi berlebih."""
    return re.sub(r"\s+", " ", str(teks).strip().lower())


def pembersihan_dasar_pemetaan(teks: str) -> str:
    """Menyamakan bentuk teks mentah dengan Komentar_Bersih untuk pemetaan 1-ke-1."""
    hasil = str(teks)
    hasil = re.sub(r"http\S+|www\S+|https\S+", "", hasil, flags=re.MULTILINE)
    hasil = re.sub(r"@\w+", "", hasil)
    hasil = re.sub(r"#\w+", "", hasil)
    hasil = hasil.lower()
    hasil = re.sub(r"[^a-z0-9\s]", "", hasil)
    return re.sub(r"\s+", " ", hasil).strip()


# 3. AUDIT KUALITAS DATA MENTAH (442 KOMENTAR)

def audit_kualitas_data_mentah(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Mengaudit integritas 442 komentar mentah:
    - Mention target @txtruangpodcast
    - URL atau indikasi spam (http/www)
    - Duplikasi teks identik
    - Komentar kosong setelah penghapusan mention saja
    - Komentar kosong setelah pembersihan RegExp menyeluruh
    """
    if "Komentar" not in df_raw.columns:
        raise ValueError("Dataset mentah harus memiliki kolom 'Komentar'.")

    komentar = df_raw["Komentar"].fillna("").astype(str)
    total = len(komentar)

    jml_mention_target = int(
        komentar.str.contains("@txtruangpodcast", case=False, regex=False).sum()
    )
    jml_url_spam = int(komentar.map(lambda s: bool(RX["url"].search(s))).sum())
    jml_duplikasi = int(komentar.duplicated(keep="first").sum())

    tanpa_mention = komentar.map(
        lambda s: re.sub(r"\s+", " ", RX["mention"].sub(" ", s)).strip()
    )
    jml_kosong_mention_saja = int(tanpa_mention.eq("").sum())

    hasil_regex = komentar.map(regex_clean_preview)
    jml_kosong_regex_penuh = int(hasil_regex.eq("").sum())
    jml_tersisa_regex_penuh = int(hasil_regex.ne("").sum())

    baris_audit = [
        {
            "Metrik_Audit": "Total komentar mentah",
            "Jumlah_Komentar": total,
            "Total_Data_Mentah": total,
            "Persentase": round(100.0, 2),
            "Keterangan": "Seluruh baris pada dataset mentah sebelum penyaringan.",
        },
        {
            "Metrik_Audit": "Memuat mention @txtruangpodcast",
            "Jumlah_Komentar": jml_mention_target,
            "Total_Data_Mentah": total,
            "Persentase": round(jml_mention_target / total * 100, 2),
            "Keterangan": "Pemeriksaan literal case-insensitive terhadap '@txtruangpodcast'.",
        },
        {
            "Metrik_Audit": "Mengandung URL atau indikasi spam (http/www)",
            "Jumlah_Komentar": jml_url_spam,
            "Total_Data_Mentah": total,
            "Persentase": round(jml_url_spam / total * 100, 2),
            "Keterangan": "Mendeteksi pola URL '\\b(?:https?://|www\\.)[^\\s<>]+'.",
        },
        {
            "Metrik_Audit": "Duplikasi teks identik",
            "Jumlah_Komentar": jml_duplikasi,
            "Total_Data_Mentah": total,
            "Persentase": round(jml_duplikasi / total * 100, 2),
            "Keterangan": "Jumlah baris duplikat persis pada kolom Komentar mentah.",
        },
        {
            "Metrik_Audit": "Komentar kosong setelah penghapusan mention saja",
            "Jumlah_Komentar": jml_kosong_mention_saja,
            "Total_Data_Mentah": total,
            "Persentase": round(jml_kosong_mention_saja / total * 100, 2),
            "Keterangan": "Hanya menghapus pola mention @username lalu merapikan spasi.",
        },
        {
            "Metrik_Audit": "Komentar kosong setelah pembersihan RegExp menyeluruh",
            "Jumlah_Komentar": jml_kosong_regex_penuh,
            "Total_Data_Mentah": total,
            "Persentase": round(jml_kosong_regex_penuh / total * 100, 2),
            "Keterangan": "Menggunakan fungsi regex_clean_preview() menyeluruh (URL, mention, tanda baca/emoji, normalisasi).",
        },
        {
            "Metrik_Audit": "Komentar masih berisi teks setelah RegExp menyeluruh",
            "Jumlah_Komentar": jml_tersisa_regex_penuh,
            "Total_Data_Mentah": total,
            "Persentase": round(jml_tersisa_regex_penuh / total * 100, 2),
            "Keterangan": "Total komentar mentah dikurangi komentar yang menjadi kosong.",
        },
    ]

    return pd.DataFrame(baris_audit)


# 4. EKSPERIMEN PEMBANDING TANPA URL / SPAM
def petakan_indikator_url(
    df_raw: pd.DataFrame,
    df_label: pd.DataFrame,
) -> pd.Series:
    """
    Menandai komentar pada dataset berlabel 401 yang berasal dari komentar mentah
    mengandung URL/indikasi spam (atau masih memuat pola URL pada teks bersih).
    """
    raw_kopi = df_raw.copy()
    raw_kopi["__has_target"] = raw_kopi["Komentar"].str.contains(
        "@txtruangpodcast", case=False, na=False, regex=False
    )
    raw_kopi["__sc"] = raw_kopi["Komentar"].map(pembersihan_dasar_pemetaan)
    raw_kopi["__has_url_raw"] = raw_kopi["Komentar"].map(
        lambda s: bool(RX["url"].search(str(s)))
    )

    raw_401 = raw_kopi.loc[
        raw_kopi["__has_target"] & raw_kopi["__sc"].ne("")
    ].reset_index(drop=True)

    label_sc = df_label["Komentar_Bersih"].map(normalisasi_spasi).reset_index(drop=True)

    if len(raw_401) != len(df_label) or not (raw_401["__sc"] == label_sc).all():
        raise ValueError(
            "Pemetaan 1-ke-1 antara dataset mentah dan dataset 401 gagal. "
            "Periksa urutan atau isi file input."
        )

    url_di_teks_label = (
        df_label["Komentar_Bersih"].map(lambda s: bool(RX["url"].search(str(s))))
        | df_label[TEXT_COL].map(lambda s: bool(RX["url"].search(str(s))))
    )
    return (raw_401["__has_url_raw"] | url_di_teks_label).reset_index(drop=True)


def deduplikasi_untuk_model(df: pd.DataFrame) -> pd.DataFrame:
    """Menghapus duplikat teks bersih sebelum split train/test, konsisten dengan skrip utama."""
    hasil = df.copy()
    hasil["__key"] = hasil["Komentar_Bersih"].map(normalisasi_spasi)
    duplikat_konflik = hasil.groupby("__key")[TARGET_COL].nunique()
    if (duplikat_konflik > 1).any():
        raise ValueError("Ditemukan komentar identik dengan label berbeda.")
    return hasil.drop_duplicates(subset="__key", keep="first").drop(columns="__key")


def evaluasi_logreg(df_unik: pd.DataFrame, nama_skenario: str) -> dict:
    """
    Melatih dan mengevaluasi Logistic Regression (TF-IDF pipeline yang sama)
    dengan 5-fold Stratified CV pada train dan split 80:20 (SEED=2026).
    """
    train, test = train_test_split(
        df_unik,
        test_size=0.20,
        random_state=SEED,
        stratify=df_unik[TARGET_COL],
    )

    x_train, y_train = train[TEXT_COL], train[TARGET_COL]
    x_test, y_test = test[TEXT_COL], test[TARGET_COL]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = cross_val_score(
        make_model("Logistic_Regression"),
        x_train,
        y_train,
        cv=cv,
        scoring="f1_macro",
        n_jobs=1,
    )

    model = make_model("Logistic_Regression")
    model.fit(x_train, y_train)
    pred = model.predict(x_test)

    return {
        "Skenario_Eksperimen": nama_skenario,
        "Model": "Logistic_Regression (TF-IDF unigram, C=0.3)",
        "Total_Data_Unik": int(len(df_unik)),
        "Jumlah_Train": int(len(train)),
        "Jumlah_Test": int(len(test)),
        "CV_5Fold_Macro_F1": round(float(np.mean(cv_scores)), 6),
        "CV_5Fold_Std_Macro_F1": round(float(np.std(cv_scores)), 6),
        "Accuracy": round(float(accuracy_score(y_test, pred)), 6),
        "Precision": round(
            float(precision_score(y_test, pred, average="macro", zero_division=0)),
            6,
        ),
        "Recall": round(
            float(recall_score(y_test, pred, average="macro", zero_division=0)),
            6,
        ),
        "Macro_F1": round(
            float(f1_score(y_test, pred, average="macro", zero_division=0)),
            6,
        ),
    }


def jalankan_eksperimen_tanpa_spam(
    df_raw: pd.DataFrame,
    df_label: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Menjalankan eksperimen pembanding antara dataset penuh vs tanpa URL/spam."""
    wajib = [TEXT_COL, "Komentar_Bersih", TARGET_COL]
    hilang = [c for c in wajib if c not in df_label.columns]
    if hilang:
        raise ValueError(f"Kolom dataset berlabel tidak lengkap: {hilang}")

    df = df_label.dropna(subset=wajib).copy().reset_index(drop=True)
    for col in wajib:
        df[col] = df[col].astype(str).str.strip()

    if not set(df[TARGET_COL].unique()).issubset(set(LABELS)):
        raise ValueError("Label_Final mengandung kelas di luar Negatif/Netral.")

    mask_url_spam = petakan_indikator_url(df_raw, df)
    df_tanpa_spam = df.loc[~mask_url_spam].copy()

    df_penuh_unik = deduplikasi_untuk_model(df)
    df_tanpa_spam_unik = deduplikasi_untuk_model(df_tanpa_spam)

    hasil_penuh = evaluasi_logreg(
        df_penuh_unik,
        "Dataset Penuh (Baseline)",
    )
    hasil_tanpa_spam = evaluasi_logreg(
        df_tanpa_spam_unik,
        "Dataset Tanpa URL/Spam",
    )

    tabel = pd.DataFrame([hasil_penuh, hasil_tanpa_spam])
    info = {
        "total_berlabel": len(df),
        "komentar_url_spam_disaring": int(mask_url_spam.sum()),
        "sisa_sebelum_dedup": len(df_tanpa_spam),
        "penuh_unik": len(df_penuh_unik),
        "tanpa_spam_unik": len(df_tanpa_spam_unik),
    }
    return tabel, info


# =========================================================
# 5. PROGRAM UTAMA
# =========================================================

def main():
    raw_path = cari_berkas(RAW_CANDIDATES, "Dataset mentah (442 komentar)")
    labeled_path = cari_berkas(LABELED_CANDIDATES, "Dataset berlabel (401 komentar)")

    print(f"[INPUT MENTAH]   {raw_path}")
    print(f"[INPUT BERLABEL] {labeled_path}")

    df_raw = pd.read_csv(raw_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    df_label = pd.read_csv(labeled_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)

    OUTPUT_TABLES.mkdir(parents=True, exist_ok=True)

    # 1. Audit kualitas data mentah
    tabel_audit = audit_kualitas_data_mentah(df_raw)
    path_audit = OUTPUT_TABLES / "audit_kualitas_data_mentah.csv"
    tabel_audit.to_csv(path_audit, index=False, encoding="utf-8-sig")

    # 2. Eksperimen pembanding tanpa URL/spam
    tabel_eksperimen, info = jalankan_eksperimen_tanpa_spam(df_raw, df_label)
    path_eksperimen = OUTPUT_TABLES / "eksperimen_tanpa_spam.csv"
    tabel_eksperimen.to_csv(path_eksperimen, index=False, encoding="utf-8-sig")

    print("\n=== AUDIT KUALITAS DATA MENTAH (442 KOMENTAR) ===")
    print(tabel_audit[["Metrik_Audit", "Jumlah_Komentar", "Persentase"]].to_string(index=False))

    print("\n=== EKSPERIMEN PEMBANDING TANPA URL/SPAM ===")
    print(
        f"Disaring: {info['komentar_url_spam_disaring']} dari {info['total_berlabel']} komentar "
        f"(tersisa {info['sisa_sebelum_dedup']} baris -> {info['tanpa_spam_unik']} teks unik)."
    )
    print(
        tabel_eksperimen[
            [
                "Skenario_Eksperimen",
                "Total_Data_Unik",
                "CV_5Fold_Macro_F1",
                "Accuracy",
                "Precision",
                "Recall",
                "Macro_F1",
            ]
        ].to_string(index=False)
    )

    print(f"\n[SIMPAN] {path_audit}")
    print(f"[SIMPAN] {path_eksperimen}")


if __name__ == "__main__":
    main()