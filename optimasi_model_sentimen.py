# -*- coding: utf-8 -*-
"""Eksperimen Data Mining Komentar-X-Mahasewa, dengan provenance label.

Hanya membaca CSV; tidak menimpa data asli. Tidak melakukan scraping/login.

Label hasil review 192 diprioritaskan; 209 sisanya masih label leksikon.
Semua skor yang mengandung label leksikon BUKAN akurasi terhadap ground truth manusia.
"""
from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedKFold, train_test_split, RepeatedStratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data' / 'model' / 'dataset_berlabel.csv'
MANUAL = ROOT / 'data' / 'validasi' / 'hasil_validasi_label_192_bersih.csv'
OUT = ROOT / 'hasil_optimasi'
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
CLASSES = ['Negatif', 'Netral']
VALID_LABELS = {'Negatif', 'Netral', 'Positif'}
# Kata negasi dipertahankan pada teks alternatif; jangan membuang 'tidak', 'belum', 'bukan'.
FILLERS = set('yang di ke dari pada untuk dengan itu ini sih nih tuh deh dong aja saja lah mah yah'.split())


def read_data(path):
    if not path.exists():
        raise FileNotFoundError(f'File belum tersedia: {path}')
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig')


def normalize(value):
    return ' '.join(str(value).casefold().strip().split())


def negasi_aman(text):
    return ' '.join(w for w in normalize(text).split() if w not in FILLERS)


def write_csv(frame, name):
    frame.to_csv(OUT / name, index=False, encoding='utf-8-sig')


def combine():
    df = read_data(RAW).reset_index(drop=True)
    if not {'Komentar_Bersih', 'Komentar_Final_AI', 'Label'}.issubset(df):
        raise ValueError('dataset_berlabel.csv perlu kolom Komentar_Bersih, Komentar_Final_AI, Label')
    df['ID_Baris'] = np.arange(1, len(df)+1)
    df['Label_Lexicon_Awal'] = df['Label'].str.strip().str.capitalize()
    if not set(df.Label_Lexicon_Awal).issubset(VALID_LABELS):
        raise ValueError('Label pada dataset sumber tidak valid.')
    df['Label_Final'] = df['Label_Lexicon_Awal']
    df['Sumber_Label'] = 'Lexicon_belum_direview'
    df['Teks_Negasi_Aman'] = df['Komentar_Bersih'].apply(negasi_aman)
    review = read_data(MANUAL)
    needed = {'ID_Baris','Komentar_Asli','Label_Final_Tim'}
    if not needed.issubset(review):
        raise ValueError('CSV review perlu kolom ID_Baris, Komentar_Asli, Label_Final_Tim')
    review = review[list(sorted(needed))].copy()
    review['ID_Baris'] = pd.to_numeric(review.ID_Baris, errors='raise').astype(int)
    review['Label_Final_Tim'] = review.Label_Final_Tim.str.strip().str.capitalize()
    review = review.loc[review.Label_Final_Tim.ne('')].copy()
    if review.ID_Baris.duplicated().any():
        raise ValueError('ID_Baris duplikat pada data review, hentikan sebelum penggabungan.')
    if not set(review.Label_Final_Tim).issubset(VALID_LABELS):
        raise ValueError('Ada label review di luar Negatif/Netral/Positif.')
    changes=[]
    for row in review.itertuples(index=False):
        idx = row.ID_Baris - 1
        if not 0 <= idx < len(df):
            raise ValueError('ID review di luar rentang data: '+str(row.ID_Baris))
        old_text = normalize(df.at[idx, 'Komentar_Bersih'])
        if old_text != normalize(row.Komentar_Asli):
            raise ValueError(f'ID {row.ID_Baris}: teks review tidak sama dengan teks sumber. '
                             'Jangan gabungkan ke dataset yang urutannya berubah!')
        old = df.at[idx,'Label_Final']
        df.at[idx,'Label_Final'] = row.Label_Final_Tim
        df.at[idx,'Sumber_Label'] = 'Manual_tim'
        changes.append({'ID_Baris':row.ID_Baris,'Label_Awal':old,
                        'Label_Manual':row.Label_Final_Tim,'Berubah':old!=row.Label_Final_Tim})
    write_csv(df,'01_dataset_401_label_gabungan.csv')
    write_csv(pd.DataFrame(changes),'02_perubahan_label_192.csv')
    # Identical text should not appear in train and test. Prefer manual label.
    dd = df.copy()
    dd['text_key'] = dd.Komentar_Bersih.map(normalize)
    dd = dd[dd.text_key.ne('')].copy()
    manual_conflict = (dd.loc[dd.Sumber_Label.eq('Manual_tim')]
                       .groupby('text_key')['Label_Final'].nunique())
    conflicts=set(manual_conflict[manual_conflict.gt(1)].index)
    if conflicts:
        write_csv(dd[dd.text_key.isin(conflicts)],'03_duplikat_konflik_manual.csv')
        dd=dd[~dd.text_key.isin(conflicts)].copy()
        warnings.warn(f'{len(conflicts)} teks dengan label manual konflik dikeluarkan dari model.')
    dd['_prefer_manual']=dd.Sumber_Label.eq('Manual_tim').astype(int)
    dd=(dd.sort_values(['_prefer_manual','ID_Baris'], ascending=[False,True])
          .drop_duplicates('text_key').sort_values('ID_Baris').reset_index(drop=True))
    dd=dd.drop(columns=['_prefer_manual'])
    write_csv(dd.drop(columns='text_key'),'03_dataset_unik_untuk_model.csv')
    print(f'[DATA] {len(df)} komentar, {len(review)} review manual, '
          f'{sum(x["Berubah"] for x in changes)} label berubah, {len(dd)} teks unik')
    print('[LABEL] Distribusi akhir:',df.Label_Final.value_counts().to_dict())
    print('[SUMBER] Label per sumber:\n',pd.crosstab(df.Sumber_Label,df.Label_Final).to_string())
    if df.Label_Final.eq('Positif').sum()==0:
        print('[PENTING] Tidak ada kelas Positif: model yang dilatih adalah BINER.')
    return df,dd


def candidate_specs():
    # Semua transformasi fitur berada di dalam Pipeline (tidak fit TF-IDF sebelum CV).
    features = {
        'kata_1gram': TfidfVectorizer(ngram_range=(1,1),sublinear_tf=True),
        'kata_1_2gram': TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True),
        'karakter_3_5': TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,sublinear_tf=True),
        'char_wb_2_5': TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=2,sublinear_tf=True),
        'gabungan_kata_char': FeatureUnion([
            ('kata',TfidfVectorizer(ngram_range=(1,1),sublinear_tf=True)),
            ('karakter',TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=2,sublinear_tf=True)),
        ]),
    }
    out = {}
    for text_col in ['Komentar_Bersih','Komentar_Final_AI','Teks_Negasi_Aman']:
        for f_name, feat in features.items():
            for alg, param in [('LogReg',0.3),('LogReg',1.0),('LinearSVM',1.0),('LinearSVM',3.0)]:
                if alg=='LogReg':
                    model=LogisticRegression(C=param,class_weight='balanced',max_iter=2500,random_state=SEED)
                else:
                    model=LinearSVC(C=param,class_weight='balanced',random_state=SEED)
                key=f'{text_col}__{f_name}__{alg}_C{param:g}'
                out[key] = (text_col, Pipeline([('fitur',clone(feat)),('model',model)]))
    return out


def old_svm():
    return Pipeline([('fitur',TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=2)),
                     ('model',LinearSVC(C=1,class_weight='balanced',random_state=SEED))])


def nb_baseline():
    return Pipeline([('fitur',TfidfVectorizer()),('model',MultinomialNB())])


def score(y,p):
    return dict(akurasi=float(accuracy_score(y,p)),macro_f1=float(f1_score(y,p,average='macro',labels=CLASSES,zero_division=0)),
                balanced_accuracy=float(balanced_accuracy_score(y,p)))


def cv_on_train(training,specs):
    source_class=training.Label_Final+'|'+training.Sumber_Label
    if source_class.value_counts().min() < 3:
        raise ValueError('Setiap kelompok sumber-label pada training perlu >=3 contoh untuk 3-fold CV.')
    folds=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED)
    candidate_rows=[]
    for i,(name,(col,base_model)) in enumerate(specs.items(),start=1):
        fold_scores=[];manual_scores=[]
        for tr,va in folds.split(training,source_class):
            tr_df,va_df=training.iloc[tr],training.iloc[va]
            model=clone(base_model).fit(tr_df[col],tr_df.Label_Final)
            pred=model.predict(va_df[col]); yt=va_df.Label_Final
            fold_scores.append(f1_score(yt,pred,average='macro',labels=CLASSES,zero_division=0))
            is_manual=va_df.Sumber_Label.eq('Manual_tim').to_numpy()
            manual_scores.append(f1_score(yt[is_manual],pred[is_manual],average='macro',labels=CLASSES,zero_division=0))
        candidate_rows.append({'Nama':name,'Kolom_Teks':col,'CV_Macro_F1':np.mean(fold_scores),
                               'CV_SD_F1':np.std(fold_scores),'CV_Manual_Macro_F1':np.mean(manual_scores)})
        if i%20==0:print(f'  ...{i}/{len(specs)} konfigurasi diuji')
    table=pd.DataFrame(candidate_rows).sort_values(['CV_Macro_F1','CV_Manual_Macro_F1'],ascending=False).reset_index(drop=True)
    write_csv(table,'05_semua_konfigurasi_cv_training.csv')
    return table


def nested_cv(data,specs):
    # Fold luar untuk estimasi out-of-fold tanpa memilih berdasarkan fold tersebut;
    # kandidat kecil dan pra-tetap untuk menghindari pencarian yang terlalu luas.
    fixed_names=[
        'Komentar_Final_AI__kata_1gram__LogReg_C0.3',
        'Komentar_Final_AI__kata_1gram__LogReg_C1',
        'Komentar_Bersih__kata_1gram__LogReg_C0.3',
        'Komentar_Bersih__char_wb_2_5__LinearSVM_C1',
        'Teks_Negasi_Aman__kata_1gram__LogReg_C0.3',
        'Komentar_Final_AI__karakter_3_5__LinearSVM_C3',
    ]
    folds=StratifiedKFold(n_splits=4,shuffle=True,random_state=91)
    key=data.Label_Final+'|'+data.Sumber_Label
    rows=[];chosen=[]
    for fi,(tr,te) in enumerate(folds.split(data,key),1):
        train=data.iloc[tr].reset_index(drop=True)
        test=data.iloc[te].copy()
        inner=StratifiedKFold(n_splits=3,shuffle=True,random_state=100+fi)
        key_inner=train.Label_Final+'|'+train.Sumber_Label
        ranks=[]
        for name in fixed_names:
            col,mdl=specs[name];s=[]
            for a,b in inner.split(train,key_inner):
                m=clone(mdl).fit(train.iloc[a][col],train.iloc[a].Label_Final)
                p=m.predict(train.iloc[b][col])
                s.append(f1_score(train.iloc[b].Label_Final,p,average='macro',labels=CLASSES,zero_division=0))
            ranks.append((float(np.mean(s)),name))
        winner=max(ranks,key=lambda x:x[0])[1]
        col,mdl=specs[winner]
        p=clone(mdl).fit(train[col],train.Label_Final).predict(test[col])
        chosen.append({'Fold_Luar':fi,'Model_Terpilih_Inner':winner})
        for (_,r),yp in zip(test.iterrows(),p):
            rows.append({'ID_Baris':r.ID_Baris,'Fold_Luar':fi,'Sumber_Label':r.Sumber_Label,
                         'Label_Aktual':r.Label_Final,'Prediksi':yp,'Benar':yp==r.Label_Final})
    oof=pd.DataFrame(rows).sort_values('ID_Baris')
    write_csv(oof,'09_prediksi_nested_cv.csv')
    write_csv(pd.DataFrame(chosen),'09_model_per_fold_nested.csv')
    return score(oof.Label_Aktual,oof.Prediksi)


def plot_bar_label(full):
    v=pd.DataFrame({'Awal':full.Label_Lexicon_Awal.value_counts(),
                    'Revisi':full.Label_Final.value_counts()}).reindex(['Negatif','Netral','Positif']).fillna(0)
    fig,ax=plt.subplots(figsize=(7,4.6));x=np.arange(3)
    b1=ax.bar(x-.18,v.Awal,.36,label='Label lexicon awal')
    b2=ax.bar(x+.18,v.Revisi,.36,label='Label gabungan revisi')
    ax.bar_label(b1,padding=3);ax.bar_label(b2,padding=3)
    ax.set_xticks(x,['Negatif','Netral','Positif']);ax.set_ylabel('Komentar')
    ax.set_title('Perubahan label pada 401 komentar');ax.legend()
    fig.tight_layout();fig.savefig(OUT/'grafik_01_distribusi_label.png',dpi=165);plt.close(fig)


def plot_cm(y,p):
    cm=confusion_matrix(y,p,labels=CLASSES)
    pd.DataFrame(cm,index=['Aktual_'+k for k in CLASSES],columns=['Prediksi_'+k for k in CLASSES]).to_csv(
        OUT/'08_confusion_matrix.csv',encoding='utf-8-sig')
    fig,ax=plt.subplots(figsize=(6,5));im=ax.imshow(cm,cmap='Blues')
    ax.set_xticks(range(2),CLASSES);ax.set_yticks(range(2),CLASSES)
    for i in range(2):
        for j in range(2):
            ax.text(j,i,cm[i,j],ha='center',va='center',fontsize=16,color='white' if cm[i,j]>cm.max()/2 else 'black')
    ax.set_ylabel('Label aktual (campuran)');ax.set_xlabel('Prediksi')
    ax.set_title('Confusion matrix — model terpilih')
    fig.colorbar(im,ax=ax,shrink=.8);fig.tight_layout()
    fig.savefig(OUT/'grafik_02_confusion_matrix.png',dpi=165);plt.close(fig)


def plot_comparison(df):
    x=np.arange(len(df));fig,ax=plt.subplots(figsize=(8.5,4.6))
    a=ax.bar(x-.17,df.Akurasi,.34,label='Akurasi');b=ax.bar(x+.17,df.Macro_F1,.34,label='Macro F1')
    ax.set_xticks(x,df.Model,rotation=12,ha='right');ax.set_ylim(0,1)
    ax.bar_label(a,fmt='%.2f',padding=3,fontsize=9);ax.bar_label(b,fmt='%.2f',padding=3,fontsize=9)
    ax.set_title('Perbandingan pada 80 data uji — label gabungan');ax.legend()
    fig.tight_layout();fig.savefig(OUT/'grafik_03_perbandingan_model.png',dpi=165);plt.close(fig)


def main():
    print('=== AUDIT & OPTIMASI KOMENTAR-X-MAHASEWA ===')
    full,unique=combine()
    if set(unique.Label_Final)!=set(CLASSES):
        raise ValueError('Eksperimen ini dirancang untuk label gabungan Negatif + Netral.')
    # Pertahankan split lama agar perbandingan baseline benar-benar pada baris yang sama.
    train_idx,test_idx=train_test_split(np.arange(len(unique)),test_size=0.2,
                                        random_state=SEED,stratify=unique.Label_Final)
    train,test=unique.iloc[train_idx].copy(),unique.iloc[test_idx].copy()
    split=unique[['ID_Baris','Label_Final','Sumber_Label']].copy();split['Subset']='Train'
    split.loc[test_idx,'Subset']='Test';write_csv(split,'04_pembagian_train_test.csv')
    print(f'[SPLIT] Train: {len(train)} | Test: {len(test)}')
    print('[CV] Memilih model HANYA dari training 3-fold, termasuk asal label...')
    specs=candidate_specs()
    cv_table=cv_on_train(train.reset_index(drop=True),specs)
    best_name=str(cv_table.iloc[0].Nama)
    print(f'[TERPILIH] {best_name}, Macro F1 CV={cv_table.iloc[0].CV_Macro_F1:.4f}')
    alternatives={
        'Dummy_mayoritas':('Komentar_Bersih',DummyClassifier(strategy='most_frequent')),
        'Naive_Bayes':('Komentar_Bersih',nb_baseline()),
        'SVM_lama':('Komentar_Bersih',old_svm()),
        'Model_terpilih_CV':specs[best_name],
        # Konfigurasi untuk studi sensitivitas, tidak digunakan memilih model akhir.
        'Alternatif_eksploratif_LR_C1':specs['Komentar_Final_AI__kata_1gram__LogReg_C1'],
    }
    rows=[];chosen_predictions=None
    for name,(col,mdl) in alternatives.items():
        m=clone(mdl).fit(train[col],train.Label_Final)
        predictions=m.predict(test[col]);metrics=score(test.Label_Final,predictions)
        rows.append({'Model':name,'Konfigurasi':col,'Akurasi':metrics['akurasi'],
                     'Macro_F1':metrics['macro_f1'],'Balanced_Accuracy':metrics['balanced_accuracy'],
                     'Benar':int((predictions==test.Label_Final).sum()),'Total':len(test)})
        print(f'  {name:28s}: Akurasi {metrics["akurasi"]:.2%}, Macro F1 {metrics["macro_f1"]:.4f}')
        if name=='Model_terpilih_CV':
            chosen_predictions=predictions
            (OUT/'07_classification_report.txt').write_text(
                classification_report(test.Label_Final,predictions,labels=CLASSES,zero_division=0),encoding='utf-8')
    eval_table=pd.DataFrame(rows);write_csv(eval_table,'07_perbandingan_model_test.csv')
    pred=test[['ID_Baris','Komentar_Bersih','Komentar_Final_AI','Label_Final','Sumber_Label']].copy()
    pred['Prediksi']=chosen_predictions;pred['Benar']=pred.Prediksi.eq(pred.Label_Final)
    write_csv(pred,'08_prediksi_test.csv')
    write_csv(pred[~pred.Benar],'08_komentar_salah_prediksi.csv')
    grouped=[]
    for source,group in pred.groupby('Sumber_Label'):
        grouped.append({'Sumber_Label':source,'Jumlah':len(group),**score(group.Label_Final,group.Prediksi)})
    write_csv(pd.DataFrame(grouped),'08_evaluasi_per_sumber_label.csv')
    plot_bar_label(full);plot_cm(test.Label_Final,chosen_predictions);plot_comparison(eval_table)
    print('[NESTED CV] Pemeriksaan tambahan dengan fold luar dan dalam...')
    nested=nested_cv(unique,specs)
    print('[NESTED CV] Akurasi',f'{nested["akurasi"]:.2%}','Macro F1',f'{nested["macro_f1"]:.4f}')
    # Model akhir dilatih ulang pada 399 komentar unik sesudah fase evaluasi.
    col,model=specs[best_name]
    final=clone(model).fit(unique[col],unique.Label_Final)
    joblib.dump({'model':final,'kolom_teks':col,'kelas':CLASSES,
                 'catatan':'Hanya biner dan 209 label masih lexicon belum direview.'},OUT/'10_model_akhir.joblib')
    metric=next(v for v in rows if v['Model']=='Model_terpilih_CV')
    result={'n_raw':len(full),'n_unique':len(unique),'n_manual':int(full.Sumber_Label.eq('Manual_tim').sum()),
            'n_lexicon_belum_direview':int(full.Sumber_Label.eq('Lexicon_belum_direview').sum()),
            'label_awal':{k:int(v) for k,v in full.Label_Lexicon_Awal.value_counts().items()},
            'label_akhir':{k:int(v) for k,v in full.Label_Final.value_counts().items()},
            'jumlah_label_berubah':int(((full.Label_Lexicon_Awal!=full.Label_Final)&full.Sumber_Label.eq('Manual_tim')).sum()),
            'jumlah_train':len(train),'jumlah_test':len(test),'model_terpilih_training_CV':best_name,
            'CV_Macro_F1':round(float(cv_table.iloc[0].CV_Macro_F1),4),
            'hasil_test_model_terpilih':metric,'nested_cv_eksploratif':nested,
            'evaluasi_per_sumber_label':grouped,
            'peringatan':['Label Positif nol, ini eksperimen dua kelas.',
                          '209 label leksikon belum diaudit manusia.',
                          '192 label manual dipilih berdasar prioritas audit, tidak acak.',
                          'Test lama telah diperiksa pada eksperimen sebelumnya, bukan holdout baru.',
                          'Tidak boleh memilih konfigurasi akhir berdasarkan skor test tertinggi.']}
    (OUT/'11_ringkasan_hasil.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\nHASIL DISIMPAN DI',OUT)
    print('Model terpilih: ',best_name)
    print('Confusion matrix dan data salah prediksi telah disimpan.')


if __name__=='__main__':
    main()
