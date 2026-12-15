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

from preprocessing_demo import (
    dari_komentar_mentah,
    proses_nlp_asli,
    proses_nlp_dengan_stemming,
)


# ==================================================
# 1. KONFIGURASI
# ==================================================

# Folder paket-1 dan sub-folder untuk menyimpan seluruh output audit & model
PAKET = Path(__file__).resolve().parent
HASIL = PAKET / 'hasil'

MODEL_PATH = HASIL / 'model_lolos_audit.joblib'
LAPORAN_PATH = HASIL / 'ringkasan_audit.json'


def cari_root():
    # Telusuri folder ke atas untuk menemukan root proyek yang berisi uas_eda_klasifikasi.py
    for lokasi in [PAKET, *PAKET.parents]:
        if (lokasi / 'uas_eda_klasifikasi.py').is_file():
            return lokasi

    raise FileNotFoundError(
        'uas_eda_klasifikasi.py tidak ditemukan.'
    )


ROOT = cari_root()
# Tambahkan folder root ke sys.path agar konfigurasi dan pembuat model utama bisa diimpor
sys.path.insert(0, str(ROOT))

from uas_eda_klasifikasi import (
    make_model,
    TEXT_COL,
    TARGET_COL,
    SEED,
)


def normalisasi(teks):
    # Ubah huruf menjadi kecil (casefold) dan rapikan spasi ganda agar perbandingan teks konsisten
    return re.sub(
        r'\s+', ' ', str(teks).casefold()
    ).strip()


def cari_dataset():
    # Cari file dataset berlabel akhir dari beberapa lokasi folder yang mungkin
    kandidat = [
        ROOT / 'data/processed/dataset_401_label_gabungan.csv',
        ROOT / 'data/dataset_401_label_gabungan.csv',
        ROOT / 'hasil_optimasi/01_dataset_401_label_gabungan.csv',
        ROOT / 'hasil_optimasi_model/dataset_401_label_gabungan.csv',
    ]

    for lokasi in kandidat:
        if lokasi.is_file():
            return lokasi

    raise FileNotFoundError(
        'Dataset berlabel akhir tidak ditemukan.'
    )


# ==================================================
# 2. BACA DATASET DAN DEDUPLIKASI
# ==================================================

def baca_dataset():
    sumber = cari_dataset()

    # Gunakan encoding utf-8-sig agar karakter BOM dari Excel/CSV Windows terbaca bersih
    df = pd.read_csv(
        sumber,
        encoding='utf-8-sig'
    )

    # Pastikan tiga kolom utama tersedia sebelum diproses lebih lanjut
    wajib = [
        'Komentar_Bersih',
        TEXT_COL,
        TARGET_COL,
    ]

    if not set(wajib).issubset(df.columns):
        raise ValueError(
            f'Kolom wajib belum lengkap: {wajib}'
        )

    # Buang baris yang memiliki nilai kosong (NaN) atau string kosong pada kolom wajib
    df = df.dropna(subset=wajib).copy()

    for kolom in wajib:
        df[kolom] = df[kolom].astype(str).str.strip()

    df = df[
        (df[TEXT_COL] != '')
        & (df['Komentar_Bersih'] != '')
    ].copy()

    # Validasi label: proyek ini klasifikasi biner (hanya Negatif dan Netral)
    if set(df[TARGET_COL]) - {'Negatif', 'Netral'}:
        raise ValueError(
            'Ada label selain Negatif dan Netral.'
        )

    # Kunci untuk mencari teks duplikat (huruf kecil + spasi rapi)
    df['kunci_bersih'] = (
        df['Komentar_Bersih'].map(normalisasi)
    )

    df['kunci_model'] = (
        df[TEXT_COL].map(normalisasi)
    )

    # Periksa apakah ada teks sama dengan label berbeda (mencegah konflik data latih)
    for kunci in ['kunci_bersih', 'kunci_model']:
        konflik = (
            df.groupby(kunci)[TARGET_COL].nunique()
        )

        if (konflik > 1).any():
            raise ValueError(
                f'Label bertentangan pada {kunci}.'
            )

    # Hapus duplikat berurutan (teks bersih lalu teks input model) agar data uji tidak bocor
    df_unik = df.drop_duplicates(
        subset='kunci_bersih'
    )

    df_unik = df_unik.drop_duplicates(
        subset='kunci_model'
    )

    # Buang kolom kunci sementara setelah deduplikasi selesai
    df_unik = df_unik.drop(
        columns=['kunci_bersih', 'kunci_model']
    )

    df = df.drop(
        columns=['kunci_bersih', 'kunci_model']
    )

    print('\n=== DATASET MAHASEWA ===')
    print('Sumber          :', sumber)
    print('Data berlabel   :', len(df))
    print('Data unik model :', len(df_unik))
    print('Duplikat dibuang:', len(df) - len(df_unik))

    return df, df_unik


# ==================================================
# 3. AUDIT DATA LEAKAGE
# ==================================================

def audit_overlap(train, test):
    # Cek irisan (overlap) antara data latih (train) dan data uji (test) pada 3 hal:
    # 1) nomor indeks baris, 2) teks Komentar_Bersih, dan 3) teks input model
    indeks = set(train.index) & set(test.index)

    bersih = (
        set(train['Komentar_Bersih'].map(normalisasi))
        & set(test['Komentar_Bersih'].map(normalisasi))
    )

    model = (
        set(train[TEXT_COL].map(normalisasi))
        & set(test[TEXT_COL].map(normalisasi))
    )

    # Kumpulkan daftar teks yang tumpang tindih (kosong jika tidak ada kebocoran)
    detail = (
        [
            {'Jenis': 'Komentar_Bersih', 'Teks': t}
            for t in sorted(bersih)
        ]
        +
        [
            {'Jenis': TEXT_COL, 'Teks': t}
            for t in sorted(model)
        ]
    )

    pd.DataFrame(
        detail,
        columns=['Jenis', 'Teks']
    ).to_csv(
        HASIL / 'audit_overlap.csv',
        index=False,
        encoding='utf-8-sig'
    )

    # Aman / lulus jika ketiga irisan di atas semuanya kosong (0)
    aman = not (indeks or bersih or model)

    print('\n=== AUDIT OVERLAP ===')
    print('Train / Test     :', len(train), '/', len(test))
    print('Indeks sama      :', len(indeks))
    print('Teks bersih sama :', len(bersih))
    print('Teks model sama  :', len(model))
    print(
        'Status           :',
        'LULUS' if aman else 'PERLU PERBAIKAN'
    )

    return aman


# ==================================================
# 4. AUDIT PIPELINE TF-IDF
# ==================================================

def audit_tfidf(train, test):
    model = make_model('Logistic_Regression')

    # Model hanya dilatih pada data training (tidak boleh melihat data testing)
    model.fit(
        train[TEXT_COL],
        train[TARGET_COL]
    )

    # Ambil komponen TF-IDF dari dalam pipeline model
    tfidf = model.named_steps['tfidf']

    # Pembanding: buat TF-IDF baru lalu fit murni hanya pada data training
    pembanding = clone(tfidf).fit(
        train[TEXT_COL]
    )

    # Verifikasi bahwa kamus kata dan bobot IDF model persis sama dengan hasil fit training saja
    vocabulary_sama = (
        tfidf.vocabulary_ == pembanding.vocabulary_
    )

    idf_sama = np.allclose(
        tfidf.idf_,
        pembanding.idf_
    )

    # Pecah teks menjadi token/kata untuk mengecek apakah ada kata khusus test yang bocor ke kamus model
    analyzer = tfidf.build_analyzer()

    token_train = {
        token
        for teks in train[TEXT_COL]
        for token in analyzer(teks)
    }

    token_test = {
        token
        for teks in test[TEXT_COL]
        for token in analyzer(teks)
    }

    # Kata yang hanya muncul di data test (tidak pernah muncul di data train)
    token_khusus_test = token_test - token_train

    # Jika token khusus test ada di vocabulary model, berarti terjadi kebocoran kosakata
    token_bocor = (
        token_khusus_test
        & set(tfidf.vocabulary_)
    )

    # Pipeline lulus audit jika kamus & IDF sesuai train dan 0 token test yang bocor
    aman = (
        vocabulary_sama
        and idf_sama
        and not token_bocor
    )

    # Uji prediksi model pada data test yang terpisah
    prediksi = model.predict(
        test[TEXT_COL]
    )

    # Hitung Accuracy (persentase benar total) dan Macro F1 (rata-rata F1 kedua kelas secara adil)
    accuracy = accuracy_score(
        test[TARGET_COL],
        prediksi
    )

    macro_f1 = f1_score(
        test[TARGET_COL],
        prediksi,
        average='macro',
        zero_division=0
    )

    print('\n=== AUDIT PIPELINE TF-IDF ===')
    print('Vocabulary sesuai train :', vocabulary_sama)
    print('IDF sesuai train        :', idf_sama)
    print('Token khusus testing    :', len(token_khusus_test))
    print('Token testing bocor     :', len(token_bocor))
    print(
        'Status pipeline        :',
        'LULUS' if aman else 'PERLU PERBAIKAN'
    )

    print('\n=== PENGUJIAN LOGISTIC REGRESSION ===')
    print(f'Accuracy : {accuracy * 100:.2f}%')
    print(f'Macro F1 : {macro_f1 * 100:.2f}%')

    return aman, accuracy, macro_f1


# ==================================================
# 5. AUDIT PREPROCESSING DAN NEGASI
# ==================================================

def audit_preprocessing(df):
    # Teks acuan yang digunakan saat training (Komentar_Final_AI)
    acuan = df[TEXT_COL].map(normalisasi)

    # Percobaan 1: proses Komentar_Bersih tanpa stemming menggunakan fungsi demo
    tanpa = (
        df['Komentar_Bersih']
        .map(proses_nlp_asli)
        .map(normalisasi)
    )

    # Percobaan 2: proses Komentar_Bersih dengan stemming menggunakan fungsi demo
    dengan = (
        df['Komentar_Bersih']
        .map(proses_nlp_dengan_stemming)
        .map(normalisasi)
    )

    # Cek baris mana saja yang hasil olahan demonya sama persis dengan Komentar_Final_AI
    cocok_tanpa = tanpa == acuan
    cocok_dengan = dengan == acuan

    # Kata negasi yang dapat mengubah makna sentimen jika sampai hilang
    negasi = {
        'tidak', 'bukan', 'belum',
        'jangan', 'tanpa', 'kurang',
        'tak', 'ga', 'gak', 'gk',
        'ngga', 'nggak'
    }

    def negasi_berkurang(hasil, target):
        # True jika kata negasi masih ada di hasil demo, tetapi berkurang/hilang di Komentar_Final_AI
        kata_hasil = str(hasil).split()
        kata_target = str(target).split()

        return any(
            kata_hasil.count(kata) > kata_target.count(kata)
            for kata in negasi
        )

    indikasi_negasi = pd.Series(
        [
            negasi_berkurang(a, b)
            for a, b in zip(dengan, acuan)
        ],
        index=df.index
    )

    # Buat tabel hasil perbandingan
    hasil = pd.DataFrame({
        'ID_Baris': (
            df['ID_Baris']
            if 'ID_Baris' in df.columns
            else df.index
        ),
        'Komentar_Bersih': df['Komentar_Bersih'],
        'Komentar_Final_AI': df[TEXT_COL],
        'NLP_Tanpa_Stemming': tanpa,
        'NLP_Dengan_Stemming': dengan,
        'Cocok_Tanpa_Stemming': cocok_tanpa,
        'Cocok_Dengan_Stemming': cocok_dengan,
        'Indikasi_Negasi_Hilang': indikasi_negasi,
    })

    # Simpan hasil seluruh komentar
    hasil.to_csv(
        HASIL / 'perbandingan_preprocessing.csv',
        index=False,
        encoding='utf-8-sig'
    )

    # Simpan komentar yang belum cocok
    hasil.loc[~cocok_dengan].to_csv(
        HASIL / 'audit_ketidakcocokan_nlp.csv',
        index=False,
        encoding='utf-8-sig'
    )

    # Simpan kasus dengan indikasi negasi hilang
    hasil.loc[indikasi_negasi].to_csv(
        HASIL / 'audit_negasi_hilang.csv',
        index=False,
        encoding='utf-8-sig'
    )

    cocok1 = int(cocok_tanpa.sum())
    cocok2 = int(cocok_dengan.sum())
    identik = cocok2 == len(df)

    print('\n=== AUDIT PREPROCESSING ===')
    print('Jumlah komentar       :', len(df))
    print('Cocok tanpa stemming  :', cocok1)
    print('Cocok dengan stemming :', cocok2)
    print('Belum cocok (stemming):', len(df) - cocok2)
    print('Indikasi negasi hilang:', int(indikasi_negasi.sum()))
    print(
        'Status NLP            :',
        'IDENTIK' if identik else 'BELUM IDENTIK'
    )

    return {
        'jumlah_diperiksa': len(df),
        'nlp_tanpa_stemming_cocok': cocok1,
        'nlp_dengan_stemming_cocok': cocok2,
        'nlp_dengan_stemming_berbeda': len(df) - cocok2,
        'nlp_identik': identik,
        'indikasi_negasi_hilang': int(indikasi_negasi.sum()),
    }


# ==================================================
# 6. JALANKAN SELURUH AUDIT
# ==================================================

def jalankan_audit():
    HASIL.mkdir(
        parents=True,
        exist_ok=True
    )

    semua, unik = baca_dataset()

    # Bagi 397 data unik menjadi 80% latih dan 20% uji dengan proporsi kelas seimbang (stratify)
    train, test = train_test_split(
        unik,
        test_size=0.20,
        random_state=SEED,
        stratify=unik[TARGET_COL]
    )

    # Jalankan ketiga tahapan audit: overlap, TF-IDF leakage, dan konsistensi preprocessing
    aman_overlap = audit_overlap(
        train, test
    )

    aman_tfidf, accuracy, macro_f1 = audit_tfidf(
        train, test
    )

    audit_nlp = audit_preprocessing(
        semua
    )

    # Audit dinyatakan LULUS hanya jika bebas overlap dan bebas kebocoran TF-IDF
    status = (
        'LULUS'
        if aman_overlap and aman_tfidf
        else 'PERLU PERBAIKAN'
    )

    laporan = {
        'data_berlabel': len(semua),
        'data_unik': len(unik),
        'train': len(train),
        'test': len(test),
        'overlap_lulus': aman_overlap,
        'tfidf_lulus': aman_tfidf,
        'audit_preprocessing': audit_nlp,
        'accuracy': float(accuracy),
        'macro_f1': float(macro_f1),
        'status': status,
        'catatan': (
            'LULUS hanya berlaku pada overlap dan TF-IDF. '
            'NLP demo belum sepenuhnya identik.'
        ),
    }

    LAPORAN_PATH.write_text(
        json.dumps(
            laporan,
            indent=2,
            ensure_ascii=False
        ),
        encoding='utf-8'
    )

    # Simpan model setelah audit dinyatakan lulus (dilatih ulang pada seluruh 397 data unik untuk demo)
    if status == 'LULUS':
        model_akhir = make_model(
            'Logistic_Regression'
        )

        model_akhir.fit(
            unik[TEXT_COL],
            unik[TARGET_COL]
        )

        joblib.dump(
            model_akhir,
            MODEL_PATH
        )

        print('\nModel demo disimpan:', MODEL_PATH)

    print('\n=== HASIL AKHIR PAKET 1 ===')
    print('Status :', status)
    print('Laporan:', LAPORAN_PATH)


# ==================================================
# 7. DEMO PREDIKSI
# ==================================================

def demo_prediksi(teks, sudah_siap=False):
    # Pastikan audit sudah pernah dijalankan dan hasilnya LULUS sebelum melakukan prediksi
    if not MODEL_PATH.is_file() or not LAPORAN_PATH.is_file():
        raise FileNotFoundError(
            'Jalankan audit Paket 1 dahulu.'
        )

    ringkasan = json.loads(
        LAPORAN_PATH.read_text(encoding='utf-8')
    )

    if ringkasan['status'] != 'LULUS':
        raise RuntimeError(
            'Audit overlap atau TF-IDF belum lulus.'
        )

    # Jika --teks-siap dipakai, teks dianggap sudah berformat Komentar_Final_AI;
    # jika --prediksi dipakai, teks mentah dibersihkan dulu dengan preprocessing_demo.py
    if sudah_siap:
        input_model = normalisasi(teks)
        mode = 'Teks siap untuk Komentar_Final_AI'
    else:
        _, input_model = dari_komentar_mentah(teks)
        mode = 'Cleaning + NLP + stemming (belum sepenuhnya identik)'

    if not input_model:
        raise ValueError(
            'Input kosong setelah preprocessing.'
        )

    # Gunakan model yang dibuat oleh program sendiri
    model = joblib.load(MODEL_PATH)

    prediksi = model.predict(
        [input_model]
    )[0]

    print('\n=== DEMO KLASIFIKASI MAHASEWA ===')
    print('Komentar   :', teks)
    print('Input model:', input_model)
    print('Mode       :', mode)
    print('Prediksi   :', prediksi)

    if (
        not sudah_siap
        and not ringkasan['audit_preprocessing']['nlp_identik']
    ):
        print(
            'Peringatan : Preprocessing demo belum '
            'identik dengan semua teks training.'
        )

    if hasattr(model, 'predict_proba'):
        probabilitas = model.predict_proba(
            [input_model]
        )[0]

        print('\nProbabilitas model:')

        for kelas, nilai in zip(
            model.classes_,
            probabilitas
        ):
            print(f'{kelas}: {nilai * 100:.2f}%')

    print(
        '\nCatatan: probabilitas model bukan kepastian.'
    )


# ==================================================
# 8. SALIN MODEL UNTUK INTEGRASI
# ==================================================

def salin_model():
    # Salin model lolos audit ke folder models/ agar bisa dipakai oleh program integrasi utama
    if not MODEL_PATH.is_file() or not LAPORAN_PATH.is_file():
        raise FileNotFoundError(
            'Model audit belum tersedia.'
        )

    ringkasan = json.loads(
        LAPORAN_PATH.read_text(encoding='utf-8')
    )

    if ringkasan['status'] != 'LULUS':
        raise RuntimeError(
            'Audit belum lulus.'
        )

    tujuan = (
        ROOT
        / 'models/logreg_tfidf_mahasewa.joblib'
    )

    tujuan.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(
        MODEL_PATH,
        tujuan
    )

    print('Model disalin ke:', tujuan)


# ==================================================
# 9. MAIN
# ==================================================

def main():
    parser = argparse.ArgumentParser(
        description='Paket 1 UAS Mahasewa'
    )

    pilihan = parser.add_mutually_exclusive_group()

    pilihan.add_argument(
        '--prediksi',
        type=str,
        help='Prediksi komentar biasa + preprocessing'
    )

    pilihan.add_argument(
        '--teks-siap',
        type=str,
        help='Prediksi teks dalam format Komentar_Final_AI'
    )

    pilihan.add_argument(
        '--salin-model',
        action='store_true',
        help='Salin model untuk integrasi'
    )

    args = parser.parse_args()

    if args.prediksi is not None:
        demo_prediksi(
            args.prediksi
        )

    elif args.teks_siap is not None:
        demo_prediksi(
            args.teks_siap,
            sudah_siap=True
        )

    elif args.salin_model:
        salin_model()

    else:
        jalankan_audit()


if __name__ == '__main__':
    main()
