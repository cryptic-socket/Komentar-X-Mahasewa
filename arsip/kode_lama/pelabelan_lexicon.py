import os
import re
import pandas as pd

input_file = "dataset_siap_AI_konteks_2.csv" if os.path.exists("dataset_siap_AI_konteks_2.csv") else "dataset_siap_AI_konteks.csv"
output_file = "dataset_berlabel_2.csv" if "_2" in input_file else "dataset_berlabel.csv"

print(f"[-] Membaca {input_file}...")
df = pd.read_csv(input_file)

# Kata positif murni (menghindari kata yang sering dipakai sarkasme di thread ini)
kata_positif = {
    'bagus', 'keren', 'mantap', 'dukung', 'setuju', 'semangat', 
    'hebat', 'pintar', 'cerdas', 'maju', 'sukses', 'membanggakan', 
    'bangga', 'apresiasi', 'salut', 'respek', 'kritis', 'solusi', 'amanah'
}

# Kata negatif diperluas sesuai kosakata aktual di dataset
kata_negatif = {
    'sewa', 'nyewa', 'disewa', 'sewaan', 'bayar', 'bayaran', 'dibayar', 'buzzer',
    'tolol', 'bodoh', 'bodo', 'jelek', 'sejelek', 'kampungan', 'dungu', 'goblok',
    'anjing', 'jamet', 'miskin', 'hancur', 'palsu', 'bohong', 'boong', 'gadungan',
    'malu', 'maluin', 'memalukan', 'aneh', 'sampah', 'gembel', 'kontol', 'mahasewa',
    'rusak', 'bego', 'miris', 'najis', 'dekil', 'maharental', 'kumuh', 'plenger',
    'jigong', 'boti', 'ngarang', 'pengkhianat', 'khianat', 'dongo', 'ajg', 'kntl',
    'bajingan', 'penjilat', 'korup', 'bloon', 'preman', 'ngamen', 'pengamen', 'amen',
    'warkop', 'rental', 'pansos', 'kusam', 'burik', 'bau', 'buladig', 'zolim', 'dzolim',
    'cosplay', 'sandiwara', 'bodong', 'cepe', '100rb', '100k', 'receh', 'nasi',
    'mabok', 'miras', 'judol', 'beler', 'komuk', 'tua', 'tuo', 'abal', 'abalabal',
    'pulupulu', 'sindikat', 'lucu', 'kocak', 'badut', 'planga', 'plongo', 'ngang',
    'ngong', 'bangsat', 'bngst', 'sialan', 'sial', 'idiot', 'oon', 'lemot', 'gagap',
    'gugup', 'ngelantur', 'ngawur', 'ngaco', 'tipu', 'penipu', 'settingan', 'setingan',
    'gimik', 'gimmick', 'norak', 'cringe', 'alay', 'boros', 'kasian', 'kasihan',
    'parah', 'rezim', 'monyet', 'disuruh', 'pura2', 'muak', 'janggal', 'insecure'
}

kata_negasi = {'tidak', 'ga', 'gak', 'gk', 'kurang', 'bukan', 'tanpa', 'tak', 'jangan'}

def hitung_sentimen(row):
    teks_bersih = str(row.get('Komentar_Bersih', '')).lower()
    teks_ai = str(row.get('Komentar_Final_AI', '')).lower()
    teks_gabungan = re.sub(r'(.)\1{2,}', r'\1', f"{teks_bersih} {teks_ai}")
    
    words = teks_gabungan.split()
    skor = 0
    kata_terhitung = set()
    
    for i, word in enumerate(words):
        if word in kata_terhitung:
            continue
        is_negated = (i > 0 and words[i-1] in kata_negasi) or (i > 1 and words[i-2] in kata_negasi)
        
        if word in kata_positif:
            skor += -1 if is_negated else 1
            kata_terhitung.add(word)
        elif word in kata_negatif:
            if is_negated and word in {'bayar', 'dibayar', 'bayaran', 'sewa', 'disewa', 'buzzer', 'bodo', 'bodoh'}:
                skor += 0
            else:
                skor += 1 if is_negated else -1
            kata_terhitung.add(word)
            
    if skor > 0:
        return 'Positif'
    elif skor < 0:
        return 'Negatif'
    else:
        return 'Netral'

df['Label'] = df.apply(hitung_sentimen, axis=1)
print("\n[+] Hasil Distribusi Label:")
print(df['Label'].value_counts())

df.to_csv(output_file, index=False, encoding='utf-8')
print(f"\n[-] Selesai! Disimpan ke {output_file}")