"""Audit label lexicon komentar X tanpa mengubah data asli.

Cara pakai (di folder repository):
    py audit_kualitas_sentimen.py

Library tambahan: tidak ada (hanya pustaka bawaan Python).

Hasil di folder audit_sentimen/:
- audit_semua_komentar.csv
- audit_positif.csv
- audit_prioritas.csv
- rekap_label_awal.csv

PENTING: Kolom label manual sengaja kosong. Kata pemicu/indikator hanya
membantu peninjauan; BUKAN label benar dan tidak boleh digunakan sebagai
pengganti anotasi manusia.
"""

from __future__ import annotations

import ast
import csv
import re
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATASET = BASE / 'dataset_berlabel.csv'
LEXICON = BASE / 'pelabelan_lexicon.py'
OUT = BASE / 'audit_sentimen'

NEGATION = re.compile(r'\b(?:tidak|tak|nggak|enggak|gak|ga|gk|bukan|belum|jangan|tanpa|kagak)\b', re.I)
SARCASM = re.compile(r'\b(?:ironis|padahal|katanya|kok|malah|masa|ngaku|janggal|sindir|pura2|pura-pura)\b|wkwk|haha', re.I)
CRITICAL = re.compile(r'\b(?:muak|janggal|gak jelas|ga jelas|aneh|salah|marah|bohong|palsu|curiga|gadungan|nyamar|tipu|keliru|bayaran|sewaan|buzzer|korup|kecewa)\b', re.I)
CONTEXTUAL_NEG = {'bayar', 'sewa', 'rental', 'lucu', 'kocak', 'warkop', 'ngamen', 'pengamen', 'nasi', 'tua', 'receh', 'miskin'}
LABELS = ('Negatif', 'Netral', 'Positif')


def read_lexicon(source: Path) -> tuple[set[str], set[str]]:
    if not source.exists():
        raise FileNotFoundError(f'File kamus tidak ditemukan: {source}')
    tree = ast.parse(source.read_text(encoding='utf-8-sig'), filename=str(source))
    lists = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ('kata_positif', 'kata_negatif'):
                    lists[target.id] = ast.literal_eval(node.value)
    if set(lists) != {'kata_positif', 'kata_negatif'}:
        raise ValueError('Tidak menemukan daftar kata_positif dan kata_negatif pada file pelabelan_lexicon.py')
    return {str(x).lower() for x in lists['kata_positif']}, {str(x).lower() for x in lists['kata_negatif']}


def compute_sentiment(text: str, positive: set[str], negative: set[str]):
    pos_hits, neg_hits = [], []
    for word in str(text).lower().split():
        if word in positive:
            pos_hits.append(word)
        elif word in negative:
            neg_hits.append(word)
    score = len(pos_hits) - len(neg_hits)
    label = 'Positif' if score > 0 else ('Negatif' if score < 0 else 'Netral')
    return pos_hits, neg_hits, score, label


def output_csv(path: Path, rows: list[dict], fields: list[str]) -> bool:
    # Hindari menimpa hasil audit manual jika skrip dijalankan ulang.
    if path.exists():
        print(f'[LEWATI] Sudah ada: {path.name} (tidak ditimpa)')
        return False
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print(f'[SIMPAN] {path.name}: {len(rows)} baris')
    return True


def main() -> None:
    if not DATASET.exists():
        raise FileNotFoundError(f'Dataset tidak ditemukan: {DATASET}\nLetakkan skrip ini sejajar dengan dataset_berlabel.csv.')
    positive, negative = read_lexicon(LEXICON)
    with DATASET.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        expected = {'Komentar_Bersih', 'Komentar_Final_AI', 'Label'}
        if not expected.issubset(set(reader.fieldnames or [])):
            raise ValueError(f'Kolom dataset tidak sesuai. Diperlukan: {sorted(expected)}. Ditemukan: {reader.fieldnames}')
        original_rows = list(reader)

    original_counts = Counter((row.get('Komentar_Bersih') or '').strip().lower() for row in original_rows)
    report = []
    for i, row in enumerate(original_rows, start=1):
        original = (row.get('Komentar_Bersih') or '').strip()
        processed = (row.get('Komentar_Final_AI') or '').strip()
        old_label = (row.get('Label') or '').strip()
        pos, neg, score, reproduced = compute_sentiment(processed, positive, negative)
        reasons = []
        if old_label == 'Positif':
            reasons.append('Label Positif: perlu cek kesesuaian dengan konteks')
        if NEGATION.search(original):
            reasons.append('Ada kata negasi dalam teks asli')
        if SARCASM.search(original):
            reasons.append('Ada petunjuk pertanyaan retoris/sarkasme; cek konteks')
        if old_label == 'Netral' and CRITICAL.search(original):
            reasons.append('Label Netral tetapi ada ungkapan kritis')
        if old_label == 'Negatif' and any(x in CONTEXTUAL_NEG for x in neg):
            reasons.append('Label Negatif dipicu kata yang bergantung pada konteks')
        if original_counts[original.lower()] > 1:
            reasons.append('Teks asli berulang')
        if reproduced != old_label:
            reasons.append('Label CSV tidak sama dengan hasil hitung ulang kamus')

        if old_label == 'Positif' or reproduced != old_label:
            priority = 'TINGGI'
        elif reasons:
            priority = 'SEDANG'
        else:
            priority = 'RENDAH'

        report.append({
            'ID_Baris': i,
            'Nomor_Baris_Di_CSV': i + 1,
            'Komentar_Asli': original,
            'Komentar_Preprocessing': processed,
            'Label_Lexicon_Awal': old_label,
            'Kata_Positif_Pemicu': ', '.join(pos),
            'Kata_Negatif_Pemicu': ', '.join(neg),
            'Skor_Lexicon': score,
            'Label_Hitung_Ulang': reproduced,
            'Alasan_Perlu_Dicek': '; '.join(reasons),
            'Prioritas_Audit': priority,
            'Label_Reviewer_1': '',
            'Label_Reviewer_2': '',
            'Label_Final_Manual': '',
            'Tema_Komentar': '',
            'Catatan_Alasan_Label': '',
        })

    fields = list(report[0]) if report else [
        'ID_Baris', 'Nomor_Baris_Di_CSV', 'Komentar_Asli', 'Komentar_Preprocessing',
        'Label_Lexicon_Awal', 'Kata_Positif_Pemicu', 'Kata_Negatif_Pemicu',
        'Skor_Lexicon', 'Label_Hitung_Ulang', 'Alasan_Perlu_Dicek', 'Prioritas_Audit',
        'Label_Reviewer_1', 'Label_Reviewer_2', 'Label_Final_Manual', 'Tema_Komentar',
        'Catatan_Alasan_Label',
    ]
    priority_rank = {'TINGGI': 0, 'SEDANG': 1, 'RENDAH': 2}
    priority_rows = sorted(
        (row for row in report if row['Prioritas_Audit'] != 'RENDAH'),
        key=lambda row: (priority_rank[row['Prioritas_Audit']], row['ID_Baris'])
    )
    initial = Counter(row['Label_Lexicon_Awal'] for row in report)
    count_priority = Counter(row['Prioritas_Audit'] for row in report)
    recap = [
        {'Label': label, 'Jumlah': initial[label], 'Persentase': f'{initial[label]/max(len(report),1)*100:.2f}%'}
        for label in LABELS
    ]
    OUT.mkdir(exist_ok=True)
    output_csv(OUT / 'audit_semua_komentar.csv', report, fields)
    output_csv(OUT / 'audit_positif.csv', [row for row in report if row['Label_Lexicon_Awal'] == 'Positif'], fields)
    output_csv(OUT / 'audit_prioritas.csv', priority_rows, fields)
    output_csv(OUT / 'rekap_label_awal.csv', recap, ['Label','Jumlah','Persentase'])

    print('\n===== HASIL AUDIT AWAL =====')
    print(f'Jumlah komentar: {len(report)}')
    print('Label awal: ' + ', '.join(f'{k}={initial[k]}' for k in LABELS))
    print('Prioritas: ' + ', '.join(f'{k}={count_priority[k]}' for k in ('TINGGI','SEDANG','RENDAH')))
    print(f'Kamus: {len(positive)} kata positif, {len(negative)} kata negatif')
    print('Perhatian: file audit berisi pemicu kata, BUKAN validasi label manusia.')
    print('Isi kolom Label_Reviewer_1 dan Label_Reviewer_2 secara independen memakai Komentar_Asli, lalu sepakati Label_Final_Manual.')

if __name__ == '__main__':
    main()
