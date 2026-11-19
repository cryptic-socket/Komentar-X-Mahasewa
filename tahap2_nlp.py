import os
import pandas as pd
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# 1. Load data bersih (mendeteksi versi _2 atau standar)
input_file = "dataset_bersih_2.csv" if os.path.exists("dataset_bersih_2.csv") else "dataset_bersih.csv"
output_file = "dataset_siap_AI_konteks_2.csv" if "_2" in input_file else "dataset_siap_AI_konteks.csv"

print(f"[-] Membaca {input_file}...")
df = pd.read_csv(input_file)

# 2. Konfigurasi Stopword Sastrawi TANPA menghapus kata negasi
print("[-] Menyiapkan modul Stopword (mempertahankan kata negasi)...")
stopword_factory = StopWordRemoverFactory()
stopwords_bawaan = set(stopword_factory.get_stop_words())

# Kata negasi WAJIB dipertahankan agar sentimen tidak berbalik makna
kata_negasi = {'tidak', 'bukan', 'jangan', 'belum', 'kurang', 'tanpa', 'tak', 'ga', 'gak', 'gk'}
stopwords_aman = stopwords_bawaan - kata_negasi

# Tambahan stopword filler percakapan X yang tidak mengubah sentimen
custom_stopwords = {
    'yg', 'aja', 'saja', 'kalo', 'klo', 'kalau', 'udah', 'udh', 'sudah',
    'sih', 'nih', 'tuh', 'nya', 'bgt', 'banget', 'sama', 'pas', 'dah', 'kan', 'ya', 'yah'
}
all_stopwords = stopwords_aman.union(custom_stopwords)

def proses_nlp(text):
    tokens = str(text).lower().split()
    # Hapus hanya stopword yang aman (tanpa stemming agar morfem & konteks tetap utuh)
    tokens_bersih = [word for word in tokens if word not in all_stopwords]
    return " ".join(tokens_bersih)

# 3. Eksekusi NLP
print("[-] Memproses penghapusan stopword...")
df['Komentar_Final_AI'] = df['Komentar_Bersih'].apply(proses_nlp)

# Hapus baris kosong setelah pembersihan
df = df[df['Komentar_Final_AI'].str.strip() != ""]

# 4. Simpan hasil akhir sesuai nama yang dibaca pelabelan_lexicon_2.py
df.to_csv(output_file, index=False, encoding='utf-8')
print(f"[-] SUKSES! {len(df)} data siap diproses disimpan ke {output_file}")