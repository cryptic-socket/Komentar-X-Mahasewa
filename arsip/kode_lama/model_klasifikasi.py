"""Perbandingan model klasifikasi sentimen Komentar-X-Mahasewa.

Metodologi:
- Reproduksi split baseline 80:20 random_state=42 tanpa stratifikasi,
  agar hasilnya dapat dibandingkan dengan model_klasifikasi.py.
- Performa beberapa model dan konfigurasi dipilih HANYA dengan stratified
  cross-validation pada data training.
- Test set tidak disentuh untuk tuning; diuji satu kali setelah seleksi.
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix,
)

BASE_DIR = Path(__file__).resolve().parent
DATASET = BASE_DIR / "dataset_berlabel.csv"
OUTPUT_DIR = BASE_DIR / "hasil_evaluasi"
LABELS = ["Negatif", "Netral", "Positif"]
RANDOM_STATE = 42


def feature_configs():
    return {
        "kata_1gram": dict(ngram_range=(1, 1), sublinear_tf=True),
        "kata_1_2gram": dict(ngram_range=(1, 2), sublinear_tf=True),
        "karakter_3_5gram": dict(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
    }


def algorithm_configs():
    for a in [0.1, 0.5, 1.0, 2.0]:
        yield f"MultinomialNB_alpha={a}", MultinomialNB(alpha=a)
    for a in [0.1, 0.5, 1.0]:
        yield f"ComplementNB_alpha={a}", ComplementNB(alpha=a)
    for c in [0.25, 1.0, 4.0]:
        yield f"LinearSVC_balanced_C={c}", LinearSVC(C=c, class_weight="balanced", random_state=RANDOM_STATE)
    for c in [0.5, 2.0, 6.0]:
        yield f"LogReg_balanced_C={c}", LogisticRegression(
            C=c, class_weight="balanced", max_iter=1500, random_state=RANDOM_STATE
        )


def make_pipeline(feature, algorithm):
    return Pipeline([
        ("tfidf", TfidfVectorizer(**feature)),
        ("model", algorithm),
    ])


def evaluate_on_test(model, name, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    macro = f1_score(y_test, pred, average="macro", labels=LABELS, zero_division=0)
    print(f"\n{'=' * 66}\n{name}\n{'=' * 66}")
    print(f"Akurasi test: {acc:.2%} | Macro F1 test: {macro:.4f}")
    print(classification_report(y_test, pred, labels=LABELS, zero_division=0))
    cm = pd.DataFrame(confusion_matrix(y_test, pred, labels=LABELS),
                      index=[f"Aktual_{x}" for x in LABELS],
                      columns=[f"Prediksi_{x}" for x in LABELS])
    print("Confusion matrix (baris = aktual, kolom = prediksi):")
    print(cm.to_string())
    return {"nama": name, "akurasi_test": acc, "macro_f1_test": macro}, pred, cm


def main():
    if not DATASET.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan: {DATASET}\n"
            "Salin uji_model_sentimen.py ke folder Komentar-X-Mahasewa (sefolder dengan CSV)."
        )

    df = pd.read_csv(DATASET).dropna(subset=["Komentar_Final_AI", "Label"]).copy()
    df["Komentar_Final_AI"] = df["Komentar_Final_AI"].astype(str)
    df["Label"] = df["Label"].astype(str).str.strip()
    unknown_labels = sorted(set(df["Label"]) - set(LABELS))
    if unknown_labels:
        raise ValueError(f"Label tak dikenal: {unknown_labels}")
    if len(df) < 20:
        raise ValueError("Dataset terlalu kecil untuk metode uji ini.")

    X = df["Komentar_Final_AI"]
    y = df["Label"]
    idx = np.arange(len(df))
    # SAMA dengan kode asli, tanpa stratify.
    
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )


    print(f"Dataset: {len(df)} baris | train: {len(X_train)} | test: {len(X_test)}")
    print("Distribusi label keseluruhan:")
    print(y.value_counts().reindex(LABELS, fill_value=0).to_string())
    print("Distribusi label testing:")
    print(y_test.value_counts().reindex(LABELS, fill_value=0).to_string())

    duplicate_count = int(X.duplicated().sum())
    overlap_count = len(set(X_train) & set(X_test))
    print(f"\nDiagnostik: {duplicate_count} teks duplikat dalam dataset")
    print(f"Diagnostik: {overlap_count} teks identik muncul pada train DAN test")
    if overlap_count:
        warnings.warn(
            "Ada teks identik pada train/test, akurasi dapat terinflasi. "
            "Untuk evaluasi lanjutan lakukan deduplikasi sebelum split.",
            stacklevel=1
        )

    # Baseline setara kode asli: TfidfVectorizer() + MultinomialNB().
    baseline = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("model", MultinomialNB()),
    ])
    results = []
    original, original_pred, original_cm = evaluate_on_test(
        baseline, "BASELINE: TF-IDF default + MultinomialNB default",
        X_train, X_test, y_train, y_test
    )
    results.append(original)

    min_class_count = int(y_train.value_counts().min())
    if min_class_count < 2:
        raise ValueError(
            "Ada kelas dengan <2 sampel training; stratified CV tidak valid. "
            "Kumpulkan lebih banyak contoh per kelas."
        )
    n_splits = min(3, min_class_count)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    print(f"\nMencoba 39 konfigurasi dengan {n_splits}-fold CV hanya pada data training...")
    cv_results = []
    candidates = {}
    for feature_name, feature_kwargs in feature_configs().items():
        for algorithm_name, algorithm in algorithm_configs():
            name = f"{feature_name} + {algorithm_name}"
            pipe = make_pipeline(feature_kwargs, algorithm)
            cv_scores = cross_validate(
                pipe, X_train, y_train,
                cv=cv,
                scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"},
                error_score="raise",
                n_jobs=1,
            )
            cv_results.append({
                "nama": name,
                "rata_accuracy_CV": float(np.mean(cv_scores["test_accuracy"])),
                "std_accuracy_CV": float(np.std(cv_scores["test_accuracy"])),
                "rata_macro_f1_CV": float(np.mean(cv_scores["test_macro_f1"])),
                "std_macro_f1_CV": float(np.std(cv_scores["test_macro_f1"])),
            })
            candidates[name] = (feature_kwargs, algorithm)

    scores = pd.DataFrame(cv_results)
    by_f1 = scores.sort_values(
        ["rata_macro_f1_CV", "rata_accuracy_CV"], ascending=False
    ).reset_index(drop=True)
    by_accuracy = scores.sort_values(
        ["rata_accuracy_CV", "rata_macro_f1_CV"], ascending=False
    ).reset_index(drop=True)

    print("\n5 konfigurasi teratas berdasarkan MACRO F1 cross-validation:")
    print(by_f1.head(5).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n5 konfigurasi teratas berdasarkan AKURASI cross-validation:")
    print(by_accuracy.head(5).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Pemilihan hanya dari train CV, tidak memilih model dari nilai test.
    selected = [
        ("TERPILIH (CV Macro F1)", str(by_f1.iloc[0]["nama"])),
        ("TERPILIH (CV Akurasi)", str(by_accuracy.iloc[0]["nama"])),
    ]
    selected_seen = set()
    OUTPUT_DIR.mkdir(exist_ok=True)
    prediction_data = pd.DataFrame({
        "Komentar_Final_AI": X_test.to_numpy(),
        "Label_Asli_Lexicon": y_test.to_numpy(),
        "Prediksi_Baseline": original_pred,
    })
    for label, name in selected:
        if name in selected_seen:
            print(f"\n{label}: sama dengan model sebelumnya ({name}).")
            continue
        selected_seen.add(name)
        feature, algo = candidates[name]
        model = make_pipeline(feature, algo)
        metric, pred, cm = evaluate_on_test(
            model, f"{label}: {name}", X_train, X_test, y_train, y_test
        )
        results.append(metric)
        short = "MacroF1" if "Macro F1" in label else "Akurasi"
        prediction_data[f"Prediksi_Terpilih_{short}"] = pred
        cm.to_csv(OUTPUT_DIR / f"confusion_matrix_{short.lower()}.csv", encoding="utf-8-sig")

    OUTPUT_DIR.mkdir(exist_ok=True)
    by_f1.to_csv(OUTPUT_DIR / "semua_konfigurasi_cv.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(results).to_csv(OUTPUT_DIR / "ringkasan_test.csv", index=False, encoding="utf-8-sig")
    prediction_data.to_csv(OUTPUT_DIR / "prediksi_data_test.csv", index=False, encoding="utf-8-sig")
    original_cm.to_csv(OUTPUT_DIR / "confusion_matrix_baseline.csv", encoding="utf-8-sig")

    print(f"\nHasil evaluasi disimpan dalam folder: {OUTPUT_DIR}")
    print("Catatan: label berasal dari lexicon otomatis, bukan ground truth manusia.")
    print("Jangan memilih parameter ulang berdasarkan hasil test ini.")


if __name__ == "__main__":
    main()
