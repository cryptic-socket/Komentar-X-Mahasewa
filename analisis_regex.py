# -*- coding: utf-8 -*-
"""Penerapan Regular Expression pada proyek Komentar-X-Mahasewa.

Jalankan: py analisis_regex.py

1. Audit pola pada 442 komentar mentah (URL, mention, hashtag, angka, pengulangan huruf).
2. Demonstrasi text cleaning BERBASIS REGEX tanpa menimpa dataset sebelumnya.
3. Analisis pola pembahasan pada 401 komentar yang sudah diberi label.
4. Simpan contoh sebelum/sesudah, tabel pola, hasil per baris, dan grafik.

PENTING: Kata/frasa yang ditemukan regex hanyalah indikator pembahasan,
BUKAN label sentimen, bukti dugaan sosial, atau validasi relevansi manual.
"""
from __future__ import annotations

import re
from pathlib import Path
import pandas as pd

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'hasil_regex'
SIAP_KUMPUL = OUT / 'siap_kumpul'


def read_first(*relative_paths: str) -> pd.DataFrame:
    for rel in relative_paths:
        p = ROOT / rel
        if p.is_file():
            return pd.read_csv(p, encoding='utf-8-sig', dtype=str, keep_default_na=False)
    raise FileNotFoundError('Tidak menemukan salah satu file:\n' + '\n'.join(relative_paths))


# Dikompilasi sekali agar dapat dipakai pada ribuan komentar secara efisien.
PATTERNS = {
    'mention': r'(?<!\w)@[\w_]+',
    'url': r'\b(?:https?://|www\.)[^\s<>]+',
    'hashtag': r'(?<!\w)#[\w_]+',
    'angka': r'\d+',
    'huruf_berulang_3plus': r'([a-z])\1{2,}',
    'tawa': r'\b(?:wkwk\w*|awokw\w*|haha\w*|hehe\w*)\b',
    'negasi': r'\b(?:tidak|tak|bukan|belum|jangan|nggak|ngga|gak|ga|gk|enggak|gada|gaada)\b',
    # Indikator tema bisa bertumpang tindih pada komentar yang sama.
    'tema_demonstrasi': r'\b(?:demo(?:nstrasi)?|aksi|unjuk[\s-]?rasa)\b',
    'tema_mahasiswa_kampus': r'\b(?:mahasiswa|mahasewa|kampus|almamater|semester|sks|ktm)\b',
    'tema_dugaan_bayaran': r'\b(?:bayar(?:an)?|di[\s-]?bayar|nyewa|sewa(?:an)?|di[\s-]?sewa)\b',
    # Mobilisasi berarti pengerahan massa, tidak selalu berarti peserta dibayar.
    'tema_mobilisasi': r'\b(?:mobilisasi|dimobilisasi|memobilisasi|pengerahan)\b',
    'tema_keaslian_identitas': r'\b(?:gadungan|palsu|identitas|abal[\s-]?abal|cosplay|settingan)\b',
    'tema_pemerintah': r'\b(?:pemerintah(?:an)?|presiden|rezim|istana|pro[\s-]?pemerintah)\b',
    'tema_penampilan': r'\b(?:muka|wajah|jersey|baju|pakaian|kaos|almamater|atribut|seragam)\b',
}
RX = {k: re.compile(v, flags=re.IGNORECASE) for k, v in PATTERNS.items()}

# Normalisasi sederhana dengan regex. Negasi TIDAK dihilangkan.
SLANG = {
    'ga': 'tidak', 'gak': 'tidak', 'gk': 'tidak', 'ngga': 'tidak',
    'nggak': 'tidak', 'enggak': 'tidak', 'gada': 'tidak ada',
    'gaada': 'tidak ada', 'yg': 'yang', 'dgn': 'dengan',
    'dg': 'dengan', 'udh': 'sudah', 'byr': 'bayar', 'bgt': 'banget',
    'blm': 'belum', 'klo': 'kalau', 'tp': 'tapi', 'krn': 'karena',
}
RX_SLANG = re.compile(r'\b(?:' + '|'.join(map(re.escape, sorted(SLANG, key=len, reverse=True))) + r')\b', re.IGNORECASE)
RX_NONALNUM = re.compile(r'[^a-z0-9\s]', re.IGNORECASE)
RX_REPEAT = re.compile(r'([a-z])\1{2,}', re.IGNORECASE)
RX_SPACE = re.compile(r'\s+')


def regex_clean_preview(value: str) -> str:
    """Versi demonstrasi, BUKAN pengganti preprocessing riset 401 komentar."""
    text = str(value)
    text = RX['url'].sub(' ', text)
    text = RX['mention'].sub(' ', text)
    # Teks hashtag tetap disimpan (mis. #mahasiswa -> mahasiswa).
    text = RX['hashtag'].sub(lambda m: ' ' + m.group()[1:] + ' ', text)
    text = text.casefold()
    text = RX_NONALNUM.sub(' ', text)
    # Pertahankan maksimal dua huruf berulang, agar "ngggak" -> "nggak".
    text = RX_REPEAT.sub(lambda m: m.group(1) * 2, text)
    text = RX_SLANG.sub(lambda m: SLANG[m.group().casefold()], text)
    text = RX_SPACE.sub(' ', text).strip()
    return text


def add_regex_features(frame: pd.DataFrame, text_column: str) -> pd.DataFrame:
    out = frame.copy()
    col = out[text_column].fillna('').astype(str)
    for name, regex in RX.items():
        out[name] = col.map(lambda s, r=regex: bool(r.search(s)))
    # Simpan cuplikan kata yang cocok; membantu audit manual / demonstrasi.
    for name in ['negasi', 'tema_dugaan_bayaran', 'tema_keaslian_identitas']:
        out['contoh_' + name] = col.map(
            lambda s, r=RX[name]: ', '.join(dict.fromkeys(m.group() for m in r.finditer(s)))[:140]
        )
    return out


def save_csv(data: pd.DataFrame, filename: str):
    p = OUT / filename
    data.to_csv(p, index=False, encoding='utf-8-sig')
    print('[SIMPAN]', p)


def run():
    OUT.mkdir(exist_ok=True)
    raw = read_first('data/mentah/dataset_komentar_x.csv', 'dataset_komentar_x.csv')
    if 'Komentar' not in raw.columns:
        raise ValueError('File mentah perlu kolom Komentar.')
    labelled = read_first('hasil_optimasi/01_dataset_401_label_gabungan.csv',
                          'hasil_optimasi_model/dataset_401_label_gabungan.csv',
                          'data/model/dataset_berlabel.csv', 'dataset_berlabel.csv')
    if 'Komentar_Bersih' not in labelled.columns:
        raise ValueError('Dataset label perlu kolom Komentar_Bersih.')

    raw = raw.copy().reset_index(drop=True)
    raw.insert(0, 'ID_Data_Mentah', range(1, len(raw) + 1))
    raw['Komentar_Regex_Demo'] = raw['Komentar'].map(regex_clean_preview)
    raw['Teks_Kosong_Setelah_Demo'] = raw['Komentar_Regex_Demo'].eq('')
    raw_features = add_regex_features(raw, 'Komentar')
    save_csv(raw_features, '01_audit_regex_442_mentah.csv')
    # BERKAS UNTUK DOSEN: hanya ID asal dan teks SETELAH regex.
    # Teks asli, deteksi pola, dan audit disimpan dalam CSV TERPISAH.
    # Menghapus baris kosong merupakan keputusan cleaning; baris sumber
    # yang tidak lolos tetap dapat ditelusuri menggunakan ID_Data_Mentah.
    SIAP_KUMPUL.mkdir(parents=True, exist_ok=True)
    hasil_kumpul = raw_features.loc[~raw_features['Teks_Kosong_Setelah_Demo']].copy()
    hasil_kumpul = hasil_kumpul.rename(columns={
        'Komentar': 'Komentar_Asli',
        'Komentar_Regex_Demo': 'Komentar_Hasil_Regex',
    })
    hasil_kumpul['Pola_Terdeteksi'] = hasil_kumpul.apply(
        lambda row: ', '.join(nama for nama in PATTERNS if row[nama]), axis=1
    )
    hasil_kumpul['Ada_Perubahan_Teks'] = (
        hasil_kumpul['Komentar_Asli'] != hasil_kumpul['Komentar_Hasil_Regex']
    )
    # File satu ini yang perlu dikumpulkan sebagai "data hasil regexp".
    file_final = SIAP_KUMPUL / 'data_hasil_regexp.csv'
    hasil_kumpul[['ID_Data_Mentah', 'Komentar_Hasil_Regex']].to_csv(
        file_final, index=False, encoding='utf-8-sig'
    )
    # Hanya untuk bukti proses / audit jika dosen meminta penjelasan.
    hasil_kumpul[['ID_Data_Mentah', 'Komentar_Asli', 'Komentar_Hasil_Regex',
                  'Ada_Perubahan_Teks', 'Pola_Terdeteksi']].to_csv(
        OUT / '02_contoh_perbandingan_sebelum_sesudah.csv',
        index=False, encoding='utf-8-sig'
    )
    terhapus = raw_features.loc[raw_features['Teks_Kosong_Setelah_Demo'],
                                ['ID_Data_Mentah', 'Komentar', 'Komentar_Regex_Demo']]
    terhapus.to_csv(OUT / '02b_baris_kosong_setelah_regex.csv',
                   index=False, encoding='utf-8-sig')
    assert len(hasil_kumpul) + len(terhapus) == len(raw_features)
    assert hasil_kumpul['Komentar_Hasil_Regex'].str.len().gt(0).all()
    print(f'[UNTUK DOSEN] {file_final} ({len(hasil_kumpul)} baris, 2 kolom teks hasil cleaning)')
    print(f'[AUDIT] {len(terhapus)} komentar kosong setelah regex, tidak dimasukkan ke file hasil')

    lab = labelled.copy().reset_index(drop=True)
    if 'ID_Baris' not in lab.columns:
        lab.insert(0, 'ID_Baris', range(1, len(lab) + 1))
    if 'Label_Final' not in lab.columns:
        lab['Label_Final'] = lab.get('Label', 'TIDAK_TERSEDIA')
        lab['Sumber_Label'] = 'Lexicon_awal_saja'
    labelled_features = add_regex_features(lab, 'Komentar_Bersih')
    save_csv(labelled_features, '02_pola_regex_401_berlabel.csv')

    # Count = jumlah KOMENTAR yang cocok, bukan jumlah kemunculan kata.
    summary = []
    for k, pattern in PATTERNS.items():
        a = int(raw_features[k].sum())
        b = int(labelled_features[k].sum())
        summary.append({'Nama_Pola': k, 'Pola_Regex': pattern,
                        'Komentar_Cocok_Mentah': a, 'Total_Mentah': len(raw_features),
                        'Komentar_Cocok_Berlabel': b, 'Total_Berlabel': len(labelled_features)})
    summary = pd.DataFrame(summary)
    save_csv(summary, '03_ringkasan_pola_regex.csv')

    theme_names = [k for k in PATTERNS if k.startswith('tema_')]
    theme_summary = (summary[summary['Nama_Pola'].isin(theme_names)]
                     [['Nama_Pola', 'Komentar_Cocok_Berlabel', 'Total_Berlabel']]
                     .sort_values('Komentar_Cocok_Berlabel', ascending=False))
    save_csv(theme_summary, '04_ringkasan_tema_regex_401.csv')

    # Revisi tim: contoh audit mencakup SEMUA pola yang terdaftar, bukan 5 pilihan saja.
    # Set menghindari komentar yang sama tercatat berulang dalam tampilan gabungan.
    sample_index = set(raw_features.head(6).index)
    sample_per_pattern = []
    coverage = []
    for name in PATTERNS.keys():
        matched = raw_features.index[raw_features[name]].tolist()
        chosen = matched[:4]   # maks. 4 contoh terawal untuk setiap pola yang memiliki match
        sample_index.update(chosen)
        coverage.append({
            'Nama_Pola': name,
            'Jumlah_Komentar_Cocok_Mentah': len(matched),
            'Jumlah_Contoh_Diambil': len(chosen),
            'Status': 'Ada contoh' if chosen else 'Tidak ditemukan kecocokan',
        })
        print(f'[SAMPEL] {name}: {len(matched)} komentar cocok, {len(chosen)} contoh audit')
        for idx in chosen:
            m = RX[name].search(raw_features.at[idx, 'Komentar'])
            sample_per_pattern.append({
                'Nama_Pola': name,
                'ID_Data_Mentah': raw_features.at[idx, 'ID_Data_Mentah'],
                'Cuplikan_Cocok': m.group(0) if m else '',
                'Komentar_Asli': raw_features.at[idx, 'Komentar'],
                'Komentar_Regex_Demo': raw_features.at[idx, 'Komentar_Regex_Demo'],
            })

    # Semua flag ikut ditampilkan sehingga tiap contoh dapat diperiksa secara lengkap.
    samples = raw_features.loc[sorted(sample_index),
        ['ID_Data_Mentah', 'Komentar', 'Komentar_Regex_Demo', *PATTERNS.keys()]].copy()
    samples['Pola_Terdeteksi'] = samples.apply(
        lambda row: ', '.join(name for name in PATTERNS if row[name]), axis=1
    )
    save_csv(samples, '05_contoh_sebelum_sesudah_regex.csv')
    save_csv(pd.DataFrame(sample_per_pattern, columns=[
        'Nama_Pola', 'ID_Data_Mentah', 'Cuplikan_Cocok',
        'Komentar_Asli', 'Komentar_Regex_Demo'
    ]), '05b_contoh_per_pola_regex.csv')
    save_csv(pd.DataFrame(coverage), '05c_cakupan_sampel_regex.csv')

    # Pemeriksaan otomatis untuk menjamin revisi tidak mencampur konsep mobilisasi/bayaran.
    assert RX['tema_mobilisasi'].search('mahasiswa dimobilisasi untuk ikut demo')
    assert not RX['tema_dugaan_bayaran'].search('mahasiswa dimobilisasi untuk ikut demo')
    assert RX['tema_dugaan_bayaran'].search('mahasiswa dibayar untuk ikut demo')
    assert RX['tema_mobilisasi'].search('pengerahan massa mahasiswa')
    assert set(samples.index).issuperset(
        idx for name in PATTERNS for idx in raw_features.index[raw_features[name]].tolist()[:4]
    ), 'Tidak semua sampel pola masuk audit gabungan.'

    # Contoh regex dari materi dosen: optionality, repeatability, character class, anchors.
    tests = [
        ('Optionality ?', r'\b(?:di)?bayar\b', 'bayar', True),
        ('Optionality ?', r'\b(?:di)?bayar\b', 'dibayar', True),
        ('Optionality ?', r'\b(?:di)?bayar\b', 'bayaran', False),
        ('Repeatability +', r'\bwk+wk\b', 'wkkwk', True),
        ('Character range [a-z]', r'\bmahasisw[a-z]+\b', 'mahasiswa', True),
        ('Group & choice |', r'\b(?:mahasiswa|mahasewa)\b', 'mahasewa', True),
        ('Special symbol \\d', r'\d+', 'angkatan 2026', True),
        ('Special symbol \\s', r'\s+', 'aksi mahasiswa', True),
        ('Anchor ^', r'^@\w+', '@txtruangpodcast demo', True),
        ('Anchor $', r'demo$', 'ikut demo', True),
    ]
    test_table = pd.DataFrame([
        {'Konsep': concept, 'Regex': p, 'Contoh': example, 'Seharusnya_Cocok': expected,
         'Hasil_Cocok': bool(re.search(p, example, re.IGNORECASE))}
        for concept, p, example, expected in tests
    ])
    if not (test_table['Seharusnya_Cocok'] == test_table['Hasil_Cocok']).all():
        raise AssertionError('Tes pola regex gagal:\n' + test_table.to_string(index=False))
    save_csv(test_table, '06_uji_pola_regex_dari_materi.csv')

    if plt is not None:
        bars = theme_summary.iloc[::-1]
        fig, ax = plt.subplots(figsize=(10, 5.6))
        ax.barh(bars['Nama_Pola'].str.replace('tema_', '', regex=False).str.replace('_', ' '),
                bars['Komentar_Cocok_Berlabel'])
        for i, count in enumerate(bars['Komentar_Cocok_Berlabel']):
            ax.text(count + 0.5, i, str(count), va='center', fontsize=9)
        ax.set_xlim(0, max(10, int(bars['Komentar_Cocok_Berlabel'].max() * 1.17)))
        ax.set_xlabel('Jumlah komentar berlabel yang cocok dengan pola')
        ax.set_title('Indikator tema komentar Mahasewa (regex, 401 baris)')
        fig.tight_layout()
        fig.savefig(OUT / '07_grafik_indikator_tema_regex.png', dpi=180)
        plt.close(fig)

    mention_case = raw['Komentar'].str.contains('@txtruangpodcast', case=False, regex=False).sum()
    report = f'''# Ringkasan penerapan Regex — Proyek Mahasewa

- Dataset mentah: **{len(raw_features)} komentar**.
- Dataset berlabel: **{len(labelled_features)} komentar**.
- Hasil pembersihan regex yang masih berisi teks: **{len(hasil_kumpul)} komentar**.
- Menjadi kosong dan tidak dimasukkan ke CSV hasil regex siap-kumpul: **{len(raw_features) - len(hasil_kumpul)} komentar**.
- CSV siap-kumpul berisi **2 kolom saja**: `ID_Data_Mentah` dan `Komentar_Hasil_Regex`.\n- Bukti sebelum–sesudah disimpan terpisah pada `02_contoh_perbandingan_sebelum_sesudah.csv`.
- Mengandung teks `@txtruangpodcast` pada mentah: **{mention_case}** (pemeriksaan literal, bukan semua jenis mention).
- URL pada mentah terdeteksi di **{int(raw_features['url'].sum())} komentar**.
- Mention jenis apa pun terdeteksi di **{int(raw_features['mention'].sum())} komentar**.
- Negasi pada komentar berlabel: **{int(labelled_features['negasi'].sum())} komentar**.
- Pemilihan contoh audit: **semua {len(PATTERNS)} pola** dalam `PATTERNS`, maksimal 4 contoh/pola jika ditemukan.
- Mobilisasi dipisah dari dugaan bayaran: pengerahan massa tidak otomatis menunjukkan pembayaran.

## Indikator tema pada 401 komentar

''' + '\n'.join(f"- {r.Nama_Pola}: **{int(r.Komentar_Cocok_Berlabel)} komentar**" for r in theme_summary.itertuples()) + '''

## Interpretasi dan batasan

Regex berguna untuk **mendeteksi pola** (URL, mention, negasi, kata tentang bayaran, mobilisasi, dll.) pada teks.
Indikator tema bukan klasifikasi topik yang telah divalidasi manusia. Satu komentar bisa cocok
pada beberapa tema, jadi jumlah antar-tema **tidak boleh dijumlahkan** menjadi 401.
Kata "bayar" tidak membuktikan bahwa demonstran dibayar, dan kata "negasi" tidak otomatis
menentukan apakah sentimennya Negatif atau Netral.

File `01_audit_regex_442_mentah.csv` dan `05_contoh_sebelum_sesudah_regex.csv` menunjukkan
hasil pembersihan **demonstratif**. Data `dataset_bersih.csv` dan `dataset_berlabel.csv`
yang sudah digunakan untuk model **tidak diubah**, sehingga ID review manual tetap aman.
CSV `siap_kumpul/data_hasil_regexp.csv` hanya berisi ID asal dan teks hasil regex yang tidak kosong,
sementara audit lengkap 442 baris tetap disimpan sebagai `01_audit_regex_442_mentah.csv`.
Jumlah baris hasil cleaning regex ini tidak harus menjadi 401 karena proses ini
tidak menerapkan filter relevansi mention dari preprocessing proyek asli.
'''
    (OUT / '00_ringkasan_hasil_regex.md').write_text(report, encoding='utf-8')
    # Berkas catatan tugas fokus pada 442 komentar RAW yang memang dikumpulkan.
    # Analisis tema dataset 401 tetap tersedia di ringkasan rinci, tetapi
    # tidak dicampurkan dalam kesimpulan regex untuk 442 komentar mentah.
    fmt_pola = '\n'.join(
        f"- `{name}`: **{int(raw_features[name].sum())} komentar**"
        for name in PATTERNS
    )
    insights_kumpul = f'''# Catatan / Insight Proses RegExp — Mahasewa

## 1. Sumber dan tujuan

RegExp diterapkan pada **{len(raw_features)} komentar mentah** di `dataset_komentar_x.csv`
untuk menghapus noise pada teks dan mendeteksi pola kata tertentu.
Pembersihan ini merupakan eksperimen RegExp untuk tugas, bukan perubahan
terhadap dataset 401 komentar yang sudah dipakai dalam pemodelan sentimen.

## 2. Hasil pembersihan teks

- Data awal: **{len(raw_features)} komentar**.
- Teks yang masih berisi hasil cleaning RegExp: **{len(hasil_kumpul)} komentar**.
- Teks menjadi kosong setelah dibersihkan: **{len(terhapus)} komentar**, disisihkan dari CSV hasil.
- File yang dikumpulkan: `data_hasil_regexp.csv` (ID sumber + komentar hasil regex).
- Contoh sebelum: `@txtruangpodcast bloon banget🤣`.
- Contoh sesudah: `bloon banget`.

Aturan cleaning: hapus URL dan mention; buang simbol/tanda baca/emoji;
simpan kata hashtag tanpa `#`; ubah ke huruf kecil; kurangi pengulangan
huruf tertentu; normalisasi beberapa singkatan seperti `yg` menjadi `yang`;
dan rapikan spasi. Kata negasi seperti `tidak` atau `bukan` tidak sengaja dihapus.

## 3. Deteksi pola pada data mentah

Angka di bawah ini adalah **jumlah komentar yang cocok dengan pola**, bukan
jumlah kemunculan kata dan bukan hasil klasifikasi sentimen:

{fmt_pola}

Satu komentar dapat cocok dengan beberapa pola; jumlah antarbaris tidak
boleh dijumlahkan untuk mencari total komentar.

## 4. Insight dan keterbatasan

- Banyak komentar berisi mention; hal ini menjelaskan mengapa hasil teks
  yang sudah dibersihkan terlihat berbeda dari teks mentah.
- Ditemukan pola kata terkait mahasiswa, dugaan bayaran, dan demonstrasi.
  Ini merupakan indikasi pembahasan, **bukan bukti tuduhan bayaran benar**.
- Kata `mobilisasi` sengaja dipisah dari `tema_dugaan_bayaran`, karena
  pengerahan peserta tidak otomatis berarti peserta dibayar.
- RegExp bekerja berdasarkan kecocokan pola, bukan pemahaman makna/sarkasme.
- Hasil cleaning **{len(hasil_kumpul)}**, berbeda dari dataset model **{len(labelled_features)}**:
  pipeline model mempunyai proses seleksi data lain (misalnya filter mention),
  sedangkan tugas ini hanya mengolah data mentah dengan RegExp.
- Untuk bukti tambahan, `02_contoh_perbandingan_sebelum_sesudah.csv` menunjukkan
  teks awal, teks hasil, serta indikator pola. Itu berkas audit, bukan berkas
  nomor 2 yang dikumpulkan.
'''
    (SIAP_KUMPUL / 'catatan_insight_regexp.md').write_text(insights_kumpul, encoding='utf-8')
    print('[UNTUK DOSEN]', SIAP_KUMPUL / 'catatan_insight_regexp.md')

    print('\n=== RINGKASAN ===')
    print(f'Mentah: {len(raw_features)} | Berlabel: {len(labelled_features)}')
    print(theme_summary.to_string(index=False))
    print(f'Sampel audit: {len(samples)} komentar unik, {len(sample_per_pattern)} entri per pola; {len(PATTERNS)} pola diperiksa')
    print('\nHasil tersimpan di:', OUT)
    print('\n=== DUA BERKAS YANG PERLU DIKUMPULKAN ===')
    print('2. hasil_regex/siap_kumpul/data_hasil_regexp.csv')
    print('3. hasil_regex/siap_kumpul/catatan_insight_regexp.md')
    print('1. Raw data: data/mentah/dataset_komentar_x.csv (sudah kamu kumpulkan)')
    print('Dataset dan model asli tidak berubah. Ini analisis pola, bukan pelabelan ulang.')


if __name__ == '__main__':
    run()
