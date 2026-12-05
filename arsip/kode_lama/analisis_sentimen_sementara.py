"""Eksperimen sementara Komentar-X-Mahasewa.

Input (letakkan di folder yang sama dengan skrip):
    dataset_berlabel.csv                <- 401 komentar dari proyek
    audit_prioritas_review_19_sementara.csv <- review (192 baris, 19 label sementara)

Output (di folder hasil_analisis_sementara/):
    dataset_berlabel_review_sementara.csv
    perubahan_label_manual.csv
    distribusi_label.csv
    kata_teratas.csv
    tema_audit_192.csv
    metrik_per_model.csv
    semua_konfigurasi_cv.csv (39 percobaan hanya pada data training)
    perbandingan_model_di_terminal (NB, LogReg, SVM GitHub, kandidat CV)
    laporan_klasifikasi_*.csv
    prediksi_test.csv
    insight_sementara.txt
    perbandingan_data_uji_sama.csv
    komentar_salah_prediksi_untuk_review.csv
    grafik *.png

Catatan: 19 label Positif awal diganti dengan Label_Keputusan_Sementara:
3 keputusan pengguna, 15 usulan AI Negatif, dan 1 asumsi Netral karena
konteks belum jelas. Semua usulan AI masih BELUM divalidasi oleh manusia.
Jika kelas Positif menjadi 0, model yang dijalankan hanya BINARY
Negatif vs Netral (bukan model 3 sentimen).
"""

from collections import Counter
from pathlib import Path
import re
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.base import clone
from sklearn.pipeline import Pipeline

BASE = Path(__file__).resolve().parent
INPUT_DATA = BASE / 'dataset_berlabel.csv'
INPUT_AUDIT = BASE / 'audit_prioritas_review_19_sementara.csv'
OUT = BASE / 'hasil_analisis_sementara'
LABELS = ['Negatif', 'Netral', 'Positif']
RANDOM_STATE = 42
RUN_CV_39 = True   # Set False jika ingin langsung melihat grafik tanpa pencarian 39 konfigurasi

STOPWORDS = set('''yang dan di ke dari ini itu atau dengan untuk pada adalah jadi ada nggak gak ga gk enggak
bukan tidak juga aja aja sih si ya yg aku kamu mereka dia kita kalian gue gua gw lu lo udah sudah
nih tuh kok mah dong sama banget lebih masih akan kan kalau kalo klo sama hanya karena karna
emang memang itu buat aja sih dalam sebagai bisa tapi cuma hanya sampai biar supaya dari nya
yg yg aja an orang tuh kaya kayak kek lah hah wkwk wkwkwk haha yaa pada para suatu semua
saat tentang untuk dari oleh buat yang sesudah sebelum begitu begini tapi namun seperti
ada apa ini dan ikut ikutnya emang memang sana sini sini saja terus jadi masa biar berarti
'''.split())


def fail(message):
    raise SystemExit('\n[ERROR] ' + message)


def clean(s):
    return ' '.join(str(s).strip().casefold().split())


def save_plot(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=180, bbox_inches='tight')
    plt.close()


def main():
    for file in [INPUT_DATA, INPUT_AUDIT]:
        if not file.exists():
            fail(f'File belum ada: {file.name}\nLetakkan CSV tersebut sejajar dengan skrip ini.')
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(INPUT_DATA, dtype=str, keep_default_na=False, encoding='utf-8-sig')
    audit = pd.read_csv(INPUT_AUDIT, dtype=str, keep_default_na=False, encoding='utf-8-sig')
    for col in ['Label', 'Komentar_Bersih']:
        if col not in data:
            fail(f'Kolom {col} tidak ditemukan di dataset_berlabel.csv. Kolom tersedia: {list(data.columns)}')
    for col in ['ID_Baris', 'Komentar_Asli', 'Label_Lexicon_Awal', 'Label_Keputusan_Sementara', 'Sumber_Label_Sementara']:
        if col not in audit:
            fail(f'Kolom {col} tidak ditemukan di CSV audit. Kolom tersedia: {list(audit.columns)}')
    if len(data) != 401:
        print(f'[PERHATIAN] Dataset berisi {len(data)} baris, bukan 401. Periksa apakah file sumber berubah.')

    if not set(data['Label']).issubset(LABELS):
        fail('Terdapat label tidak dikenal dalam dataset_berlabel.csv.')
    original_labels = data['Label'].copy()
    data.insert(0, 'ID_Baris', np.arange(1, len(data) + 1))
    data['Label_Lexicon_Awal'] = original_labels
    data['Status_Label'] = 'Lexicon (belum divalidasi manual)'

    # Audit memakai nomor baris dari 1 (bukan baris fisik CSV termasuk header).
    # Verifikasi teks ASLI dan label awal untuk mencegah keliru menggabungkan
    # data apabila dataset_berlabel.csv berubah setelah audit dikerjakan.
    used = set()
    updates = []
    for _, row in audit.iterrows():
        label_baru = row['Label_Keputusan_Sementara'].strip()
        if not label_baru:
            continue
        if label_baru not in LABELS:
            fail(f"Label_Keputusan_Sementara tidak valid untuk ID {row['ID_Baris']}: {label_baru}")
        try:
            idx = int(row['ID_Baris']) - 1
        except ValueError:
            fail(f"ID_Baris tidak valid: {row['ID_Baris']!r}")
        if idx < 0 or idx >= len(data) or idx in used:
            fail(f"ID_Baris di luar batas atau duplikat: {row['ID_Baris']}")
        used.add(idx)
        komentar_sumber = clean(data.iloc[idx]['Komentar_Bersih'])
        komentar_audit = clean(row['Komentar_Asli'])
        if komentar_sumber != komentar_audit:
            fail(f"ID {idx+1}: teks dataset tidak sesuai dengan audit!\n"
                 'Jangan gabungkan CSV jika versi dataset berbeda. Gunakan dataset_berlabel.csv saat audit dibuat.')
        label_awal = str(original_labels.iloc[idx]).strip()
        if label_awal != row['Label_Lexicon_Awal'].strip():
            fail(f"ID {idx+1}: label awal berubah ({label_awal} vs {row['Label_Lexicon_Awal']}).")
        data.loc[idx, 'Label'] = label_baru
        data.loc[idx, 'Status_Label'] = str(row['Sumber_Label_Sementara']).strip()
        updates.append({
            'ID_Baris': idx + 1,
            'Komentar_Asli': data.loc[idx, 'Komentar_Bersih'],
            'Label_Sebelum': label_awal,
            'Label_Sesudah': label_baru,
            'Status': str(row['Sumber_Label_Sementara']).strip(),
        })

    if not updates:
        fail('Belum ada Label_Keputusan_Sementara di CSV audit.')
    if len(updates) != 19:
        fail(f'Diharapkan 19 koreksi label Positif, tetapi ada {len(updates)}. Periksa file audit.')
    data.to_csv(OUT / 'dataset_berlabel_review_sementara.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(updates).to_csv(OUT / 'perubahan_label_sementara.csv', index=False, encoding='utf-8-sig')
    print(f'\n[OK] {len(data)} komentar; {len(updates)} keputusan review diterapkan: {[u["ID_Baris"] for u in updates]}')

    # GRAFIK 1: distribusi label awal vs. sesudah keputusan manual.
    before = original_labels.value_counts().reindex(LABELS, fill_value=0)
    after = data['Label'].value_counts().reindex(LABELS, fill_value=0)
    table = pd.DataFrame({'Sentimen': LABELS,
                          'Label_Awal': before.values,
                          'Label_Sementara': after.values})
    table.to_csv(OUT / 'distribusi_label.csv', index=False, encoding='utf-8-sig')
    x = np.arange(len(LABELS))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    b1 = ax.bar(x - 0.2, before.values, 0.4, label='Awal (lexicon)')
    b2 = ax.bar(x + 0.2, after.values, 0.4, label='Sementara (19 review)')
    ax.bar_label(b1, padding=3)
    ax.bar_label(b2, padding=3)
    ax.set_xticks(x, LABELS)
    ax.set_ylabel('Jumlah komentar')
    ax.set_title('Distribusi Sentimen: Sebelum vs Sesudah Review Sementara')
    ax.legend()
    ax.set_ylim(0, max(before.max(), after.max()) * 1.18)
    save_plot('01_distribusi_sentimen.png')

    # GRAFIK 2: kata yang sering muncul dalam semua komentar ASLI.
    counts = Counter()
    for raw in data['Komentar_Bersih']:
        raw = re.sub(r'https?://\S+|@\w+', ' ', str(raw).lower())
        counts.update(w for w in re.findall(r'[a-zA-Z]{3,}', raw)
                      if w not in STOPWORDS)
    top_words = counts.most_common(15)
    pd.DataFrame(top_words, columns=['Kata', 'Frekuensi']).to_csv(
        OUT / 'kata_teratas.csv', index=False, encoding='utf-8-sig')
    if top_words:
        fig, ax = plt.subplots(figsize=(9, 6))
        words = [w for w, _ in top_words][::-1]
        nums = [v for _, v in top_words][::-1]
        ax.barh(words, nums)
        ax.set_xlabel('Jumlah kemunculan kata (bukan jumlah komentar)')
        ax.set_title('15 Kata Paling Sering Muncul dalam Komentar Asli')
        for i, num in enumerate(nums):
            ax.text(num, i, f' {num}', va='center')
        ax.set_xlim(0, max(nums) * 1.15)
        save_plot('02_kata_tersering.png')

    # GRAFIK 3: tema AI hanya untuk 192 komentar yang masuk audit.
    # Ini bukan estimasi tema seluruh dataset, dan bukan validasi manual.
    if 'Tema_Usulan_AI' in audit:
        tema = audit['Tema_Usulan_AI'].replace('', 'Belum diusulkan').value_counts()
        tema.rename_axis('Tema_Usulan_AI').reset_index(name='Jumlah').to_csv(
            OUT / 'tema_audit_192.csv', index=False, encoding='utf-8-sig')
        fig, ax = plt.subplots(figsize=(10, 5))
        labels = tema.index.tolist()[::-1]
        n = tema.values[::-1]
        ax.barh(labels, n)
        ax.set_title(f'Tema USULAN AI pada {len(audit)} Komentar Audit (Belum Final)')
        ax.set_xlabel('Jumlah komentar dalam subset audit')
        for i, num in enumerate(n):
            ax.text(num, i, f' {num}', va='center')
        ax.set_xlim(0, max(n) * 1.18)
        save_plot('03_tema_audit_192.png')

    # MODEL: satu split stratified; teks identik dideduplikasi SEBELUM split.
    # Jika satu teks punya label berbeda, kelompok tersebut dieksklusikan dari
    # evaluasi, dilaporkan ke pengguna agar tidak menghapus konflik diam-diam.
    # Samakan prioritas teks dengan model_klasifikasi.py terbaru di GitHub:
    # pilih Komentar_Bersih dahulu, lalu fallback ke Komentar_Final_AI.
    text_col = 'Komentar_Bersih' if 'Komentar_Bersih' in data.columns else 'Komentar_Final_AI'
    work = data[data[text_col].astype(str).str.strip().ne('')].copy()
    work['_key'] = work['Komentar_Bersih'].map(clean)
    conflicts = work.groupby('_key')['Label'].nunique()
    conflicting_keys = set(conflicts[conflicts > 1].index)
    if conflicting_keys:
        conflicting_rows = work[work['_key'].isin(conflicting_keys)].drop(columns=['_key'])
        conflicting_rows.to_csv(OUT / 'duplikat_label_konflik.csv', index=False, encoding='utf-8-sig')
        work = work[~work['_key'].isin(conflicting_keys)]
    duplicate_count = int(work.duplicated('_key').sum())
    work = work.drop_duplicates('_key').copy()
    counts_split = work['Label'].value_counts().reindex(LABELS, fill_value=0)
    active_labels = [lab for lab in LABELS if counts_split[lab] >= 2]
    if len(active_labels) < 2:
        fail('Tidak cukup dua kelas untuk model klasifikasi; insight dan grafik sudah disimpan.')
    if counts_split['Positif'] == 0:
        print('\n[PERINGATAN] Tidak ada data Positif setelah review sementara.')
        print('Model berikut hanya BINARY (Negatif vs Netral), BUKAN model tiga kelas.')
        print('Akurasi model binary ini TIDAK boleh dibandingkan langsung dengan 82,72% sebelumnya.')
    elif any(counts_split[lab] < 2 for lab in LABELS):
        print('[PERINGATAN] Setidaknya satu kelas terlalu sedikit; hanya kelas tersedia yang bisa dievaluasi.')

    indices = np.arange(len(work))
    train_ix, test_ix = train_test_split(indices, test_size=0.2,
                                         random_state=RANDOM_STATE,
                                         stratify=work['Label'])
    X_train = work.iloc[train_ix][text_col].astype(str)
    X_test = work.iloc[test_ix][text_col].astype(str)
    y_train = work.iloc[train_ix]['Label']
    y_test = work.iloc[test_ix]['Label']

    print('\n' + '=' * 68)
    print('EVALUASI MODEL PADA DATASET REVIEW SEMENTARA')
    print('=' * 68)
    print('Kolom teks:', text_col)
    print('Jumlah data unik untuk evaluasi:', len(work))
    print('Training:', len(train_ix), '| Testing:', len(test_ix))
    print('Distribusi label testing:')
    print(y_test.value_counts().reindex(LABELS, fill_value=0).to_string())
    print('PENTING: bila Positif = 0, ini evaluasi DUA kelas.')

    models = {
        'Naive_Bayes': Pipeline([
            ('tfidf', TfidfVectorizer()),
            ('classifier', MultinomialNB()),
        ]),
        'Logistic_Regression': Pipeline([
            ('tfidf', TfidfVectorizer(analyzer='char_wb',
                                       ngram_range=(3, 5), sublinear_tf=True)),
            ('classifier', LogisticRegression(C=2.0, class_weight='balanced',
                                               max_iter=1500, random_state=RANDOM_STATE)),
        ]),
        # Replikasi konfigurasi terbaru model_klasifikasi.py (main GitHub):
        # gabungan word n-gram 1-2 dan char_wb n-gram 3-5, SVM C=0.5.
        'Linear_SVM_GitHub': Pipeline([
            ('tfidf', FeatureUnion([
                ('word', TfidfVectorizer(ngram_range=(1, 2), min_df=1,
                                         sublinear_tf=True)),
                ('char', TfidfVectorizer(analyzer='char_wb',
                                         ngram_range=(3, 5), min_df=2,
                                         sublinear_tf=True)),
            ])),
            ('classifier', LinearSVC(C=0.5, class_weight='balanced',
                                     random_state=RANDOM_STATE, dual='auto')),
        ]),
    }
    # Tahap ini sama dengan evaluasi panjang sebelumnya: 39 kombinasi
    # divalidasi secara cross-validation pada TRAIN saja (bukan test).
    # Karena 19 label awal Positif sudah dikoreksi, pencarian ini hanya
    # mengevaluasi 2 kelas. Jangan bandingkan skor dengan tes tiga kelas.
    if RUN_CV_39:
        feature_options = {
            'kata_1gram': {'ngram_range': (1, 1), 'sublinear_tf': True},
            'kata_1_2gram': {'ngram_range': (1, 2), 'sublinear_tf': True},
            'karakter_3_5gram': {'analyzer': 'char_wb',
                                  'ngram_range': (3, 5), 'sublinear_tf': True},
        }
        algorithm_options = []
        for alpha in [0.1, 0.5, 1.0, 2.0]:
            algorithm_options.append((f'MultinomialNB_alpha={alpha}', MultinomialNB(alpha=alpha)))
        for alpha in [0.1, 0.5, 1.0]:
            algorithm_options.append((f'ComplementNB_alpha={alpha}', ComplementNB(alpha=alpha)))
        for c in [0.25, 1.0, 4.0]:
            algorithm_options.append((f'LinearSVC_balanced_C={c}',
                        LinearSVC(C=c, class_weight='balanced', random_state=RANDOM_STATE)))
        for c in [0.5, 2.0, 6.0]:
            algorithm_options.append((f'LogReg_balanced_C={c}',
                        LogisticRegression(C=c, class_weight='balanced',
                                           max_iter=1500, random_state=RANDOM_STATE)))
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
        configs = {}
        cv_rows = []
        print('\nMencoba 39 konfigurasi dengan 3-fold CV HANYA pada training...')
        for feat_name, feat_args in feature_options.items():
            for alg_name, alg in algorithm_options:
                name = feat_name + ' + ' + alg_name
                pipe = Pipeline([('tfidf', TfidfVectorizer(**feat_args)),
                                 ('classifier', alg)])
                scores = cross_validate(pipe, X_train, y_train, cv=cv,
                                        scoring={'accuracy': 'accuracy', 'macro_f1': 'f1_macro'},
                                        error_score='raise', n_jobs=1)
                cv_rows.append({
                    'nama': name,
                    'rata_accuracy_CV': float(scores['test_accuracy'].mean()),
                    'rata_macro_f1_CV': float(scores['test_macro_f1'].mean()),
                    'std_accuracy_CV': float(scores['test_accuracy'].std()),
                    'std_macro_f1_CV': float(scores['test_macro_f1'].std()),
                })
                configs[name] = pipe
        cv_table = pd.DataFrame(cv_rows)
        cv_table.to_csv(OUT / 'semua_konfigurasi_cv.csv', index=False, encoding='utf-8-sig')
        cv_by_f1 = cv_table.sort_values(['rata_macro_f1_CV', 'rata_accuracy_CV'],
                                         ascending=False).reset_index(drop=True)
        cv_by_accuracy = cv_table.sort_values(['rata_accuracy_CV', 'rata_macro_f1_CV'],
                                               ascending=False).reset_index(drop=True)
        print('\n5 konfigurasi teratas berdasarkan MACRO F1 cross-validation:')
        print(cv_by_f1.head(5).to_string(index=False, float_format=lambda x: f'{x:.4f}'))
        print('\n5 konfigurasi teratas berdasarkan AKURASI cross-validation:')
        print(cv_by_accuracy.head(5).to_string(index=False, float_format=lambda x: f'{x:.4f}'))
        winner_f1 = str(cv_by_f1.iloc[0]['nama'])
        winner_acc = str(cv_by_accuracy.iloc[0]['nama'])
        models['Terpilih_CV_MacroF1'] = configs[winner_f1]
        print('\nModel terpilih (CV Macro F1):', winner_f1)
        if winner_acc != winner_f1:
            models['Terpilih_CV_Akurasi'] = configs[winner_acc]
            print('Model terpilih (CV akurasi):', winner_acc)
        else:
            print('Model terpilih (CV akurasi): sama dengan CV Macro F1')

    metrics = []
    preds = pd.DataFrame({
        'ID_Baris': work.iloc[test_ix]['ID_Baris'].to_numpy(),
        'Komentar_Asli': work.iloc[test_ix]['Komentar_Bersih'].to_numpy(),
        'Label_Aktual_Sementara': y_test.to_numpy(),
    })
    for model_name, pipe in models.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        score = {
            'Model': model_name,
            'Jumlah_Training': len(train_ix),
            'Jumlah_Testing': len(test_ix),
            'Akurasi': round(accuracy_score(y_test, y_pred), 4),
            'Macro_F1': round(f1_score(y_test, y_pred, average='macro', labels=active_labels, zero_division=0), 4),
            'Recall_Positif': (round(classification_report(y_test, y_pred,
                                     labels=active_labels, zero_division=0, output_dict=True)['Positif']['recall'], 4)
                              if 'Positif' in active_labels else None),
        }
        metrics.append(score)
        preds['Prediksi_' + model_name] = y_pred
        recall_txt = f"{score['Recall_Positif']:.4f}" if score['Recall_Positif'] is not None else 'N/A (kelas Positif tidak ada)'
        print('\n' + '=' * 68)
        print(f'MODEL: {model_name}')
        print('=' * 68)
        print(f"Akurasi test: {score['Akurasi']:.2%} | Macro F1: {score['Macro_F1']:.4f}")
        print(f'Recall Positif: {recall_txt}')
        print('\nClassification report:')
        print(classification_report(y_test, y_pred, labels=active_labels,
                                    zero_division=0))
        cr = pd.DataFrame(classification_report(y_test, y_pred, labels=active_labels,
                                                zero_division=0, output_dict=True)).T
        cr.to_csv(OUT / f'laporan_klasifikasi_{model_name}.csv', encoding='utf-8-sig')
        cm = confusion_matrix(y_test, y_pred, labels=active_labels)
        cm_print = pd.DataFrame(cm,
                                index=[f'Aktual_{x}' for x in active_labels],
                                columns=[f'Prediksi_{x}' for x in active_labels])
        print('Confusion matrix (baris = aktual, kolom = prediksi):')
        print(cm_print.to_string())
        cm_print.to_csv(OUT / f'confusion_matrix_{model_name}.csv', encoding='utf-8-sig')
        fig, ax = plt.subplots(figsize=(6, 5))
        img = ax.imshow(cm)
        fig.colorbar(img, ax=ax, shrink=0.75)
        ax.set_xticks(np.arange(len(active_labels)), active_labels)
        ax.set_yticks(np.arange(len(active_labels)), active_labels)
        ax.set_xlabel('Prediksi')
        ax.set_ylabel('Label aktual sementara')
        ax.set_title(f'Confusion Matrix — {model_name.replace("_", " ")}')
        for i in range(len(active_labels)):
            for j in range(len(active_labels)):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                        color=('white' if cm[i, j] > cm.max() / 2 else 'black'))
        save_plot(f'04_confusion_matrix_{model_name}.png')

    pd.DataFrame(metrics).to_csv(OUT / 'metrik_per_model.csv', index=False, encoding='utf-8-sig')

    # DIAGNOSTIK YANG LEBIH ADIL:
    # Latih SATU arsitektur tetap (Linear SVM GitHub) pada dua versi label.
    # Gunakan ID train/test yang PERSIS SAMA dan nilai keduanya terhadap
    # label review sementara yang sama (jangan membandingkan split berbeda).
    # Perbandingan ini mengisolasi efek pelabelan, tetapi label AI tetap
    # belum bisa dianggap kebenaran final.
    original_train = work.iloc[train_ix]['Label_Lexicon_Awal'].astype(str)
    original_test = work.iloc[test_ix]['Label_Lexicon_Awal'].astype(str)
    model_lexicon = clone(models['Linear_SVM_GitHub'])
    model_review = clone(models['Linear_SVM_GitHub'])
    model_lexicon.fit(X_train, original_train)
    model_review.fit(X_train, y_train)
    pred_lexicon = model_lexicon.predict(X_test)
    pred_review = model_review.predict(X_test)
    perbandingan_sama = pd.DataFrame([
        {
            'Skenario': 'Latih label lexicon; uji label lexicon',
            'Arsitektur': 'Linear SVM GitHub (tetap)',
            'Jumlah_Testing_Sama': len(test_ix),
            'Akurasi': round(accuracy_score(original_test, pred_lexicon), 4),
            'Macro_F1': round(f1_score(original_test, pred_lexicon, labels=[lab for lab in LABELS if lab in set(original_train) | set(original_test)], average='macro', zero_division=0), 4),
            'Catatan': 'Referensi lama; target evaluasi adalah label lexicon awal',
        },
        {
            'Skenario': 'Latih label lexicon; uji label review sementara',
            'Arsitektur': 'Linear SVM GitHub (tetap)',
            'Jumlah_Testing_Sama': len(test_ix),
            'Akurasi': round(accuracy_score(y_test, pred_lexicon), 4),
            'Macro_F1': round(f1_score(y_test, pred_lexicon, labels=active_labels, average='macro', zero_division=0), 4),
            'Catatan': 'Untuk membandingkan dengan baris berikut, target dan data uji SAMA',
        },
        {
            'Skenario': 'Latih label review; uji label review sementara',
            'Arsitektur': 'Linear SVM GitHub (tetap)',
            'Jumlah_Testing_Sama': len(test_ix),
            'Akurasi': round(accuracy_score(y_test, pred_review), 4),
            'Macro_F1': round(f1_score(y_test, pred_review, labels=active_labels, average='macro', zero_division=0), 4),
            'Catatan': 'Bandingkan dengan baris kedua; kedua model dinilai pada label uji yang SAMA',
        },
    ])
    perbandingan_sama.to_csv(OUT / 'perbandingan_data_uji_sama.csv', index=False, encoding='utf-8-sig')
    print('\n' + '=' * 68)
    print('DIAGNOSTIK: Linear SVM dengan data uji tetap')
    print('=' * 68)
    print(perbandingan_sama[['Skenario', 'Akurasi', 'Macro_F1']].to_string(index=False))
    print('Perbandingan yang PALING RELEVAN: baris 2 vs 3 (target uji sama).')
    print('PENTING: target review sebagian usulan AI, belum divalidasi manusia.')

    daftar_gagal = pd.DataFrame({
        'ID_Baris': work.iloc[test_ix]['ID_Baris'].to_numpy(),
        'Komentar': X_test.to_numpy(),
        'Label_Lexicon_Awal': original_test.to_numpy(),
        'Label_Review_Sementara': y_test.to_numpy(),
        'Prediksi_Model_Lexicon': pred_lexicon,
        'Prediksi_Model_Review': pred_review,
    })
    daftar_gagal['Salah_Model_Review'] = daftar_gagal['Prediksi_Model_Review'] != daftar_gagal['Label_Review_Sementara']
    daftar_gagal['Salah_Model_Lexicon_pada_Label_Review'] = daftar_gagal['Prediksi_Model_Lexicon'] != daftar_gagal['Label_Review_Sementara']
    daftar_gagal[daftar_gagal['Salah_Model_Review']].to_csv(
        OUT / 'komentar_salah_prediksi_untuk_review.csv', index=False, encoding='utf-8-sig')
    print(f'Komentar salah prediksi model review: {daftar_gagal["Salah_Model_Review"].sum()} dari {len(daftar_gagal)}')

    print('\n' + '=' * 68)
    print('RINGKASAN PERBANDINGAN MODEL')
    print('=' * 68)
    print(pd.DataFrame(metrics)[['Model', 'Akurasi', 'Macro_F1', 'Recall_Positif']].to_string(index=False))
    preds.to_csv(OUT / 'prediksi_test.csv', index=False, encoding='utf-8-sig')
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(metrics))
    vals1 = [m['Akurasi'] * 100 for m in metrics]
    vals2 = [m['Macro_F1'] * 100 for m in metrics]
    b1 = ax.bar(x - 0.2, vals1, 0.4, label='Akurasi (%)')
    b2 = ax.bar(x + 0.2, vals2, 0.4, label='Macro F1 (x100)')
    ax.bar_label(b1, fmt='%.1f', padding=3)
    ax.bar_label(b2, fmt='%.1f', padding=3)
    ax.set_xticks(x, [m['Model'].replace('_', ' ') for m in metrics])
    ax.set_ylim(0, 110)
    ax.set_ylabel('Nilai pada data testing')
    ax.set_title('Perbandingan Performa Model (Eksperimen Sementara)')
    ax.legend()
    save_plot('05_perbandingan_model.png')

    notes = [
        'RINGKASAN INSIGHT SEMENTARA — KOMENTAR X',
        '=' * 50,
        f'Dataset sumber: {len(data)} komentar.',
        f'Keputusan label sementara: {len(updates)} ID (3 pengguna, 15 usulan AI Negatif, 1 asumsi AI Netral).',
        'Distribusi label semula: ' + ', '.join(f'{lab}={before[lab]}' for lab in LABELS) + '.',
        'Distribusi setelah keputusan sementara: ' + ', '.join(f'{lab}={after[lab]}' for lab in LABELS) + '.',
        f'Kata yang paling sering muncul: {", ".join(w for w, _ in top_words[:8])}.',
        f'Model memakai {len(work)} teks asli unik, {len(train_ix)} training, {len(test_ix)} testing.',
        f'Teks duplikat yang disisihkan: {duplicate_count}; grup konflik label: {len(conflicting_keys)}.',
        '',
        'BATASAN METODOLOGI:',
        '- Label lain masih dari lexicon otomatis; bukan ground truth manusia.',
        '- Dari 19 perubahan, 3 mengikuti keputusan pengguna; 16 lainnya adalah usulan/asumsi AI dan BUKAN validasi manusia.',
        '- Karena label Positif menjadi nol, hasil model HANYA klasifikasi dua kelas Negatif/Netral.',
        '- Ke-39 konfigurasi dipilih melalui cross-validation di data training, bukan menggunakan data testing.',
        '- Hasil klasifikasi dua kelas tidak sebanding dengan akurasi 82,72% model tiga kelas.',
        '- Tema_Usulan_AI pada 192 komentar adalah usulan awal, BUKAN validasi dan BUKAN estimasi seluruh 401 komentar.',
        '- Frekuensi kata menggambarkan percakapan, bukan membuktikan kebenaran tuduhan dalam komentar.',
        '- Model Linear_SVM_GitHub memakai konfigurasi yang sama dengan model_klasifikasi.py terbaru, tetapi data, label, dan evaluasinya berbeda.',
        '- Hasil test sekarang tidak boleh dibandingkan satu-banding-satu dengan 82,72% lama bila split/label/deduplikasi berbeda.',
        '- Pengujian berulang berdasarkan test set bisa bias; tetapkan evaluasi final setelah review lengkap.',
        '- File perbandingan_data_uji_sama.csv menguji model bertarget sama dengan arsitektur dan baris uji tetap.',
        '- Jangan menafsirkan perbedaan dari label review sementara sebagai bukti akurasi dunia nyata.',
        '- File komentar_salah_prediksi_untuk_review.csv membantu audit kesalahan, bukan untuk mengganti label supaya menyesuaikan output model.',
    ]
    (OUT / 'insight_sementara.txt').write_text('\n'.join(notes) + '\n', encoding='utf-8')
    print(f'\n[SUKSES] Hasil disimpan di: {OUT}')
    print('Penting: output masih SEMENTARA; bukan evaluasi final tiga kelas.')


if __name__ == '__main__':
    main()
