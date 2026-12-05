import os
import re
import pandas as pd

# 1. Load dataset mentah (otomatis mendeteksi versi _2 atau standar)
input_file = "dataset_komentar_x.csv" if os.path.exists("dataset_komentar_x.csv") else "dataset_komentar_x.csv"
output_file = "dataset_bersih.csv" if "_2" in input_file else "dataset_bersih.csv"

print(f"[-] Membaca {input_file}...")
df = pd.read_csv(input_file)

# 2. Filter Iklan (Data Mining Trick)
if 'Komentar' in df.columns:
    df = df[df['Komentar'].str.contains('@txtruangpodcast', case=False, na=False)]
    print(f"[-] Setelah iklan dibuang, tersisa {len(df)} komentar organik.")

# Kamus normalisasi bahasa gaul & singkatan X
slang_dict = {
    'ga': 'tidak', 'gak': 'tidak', 'gk': 'tidak', 'ngga': 'tidak', 'nggak': 'tidak',
    'gada': 'tidak ada', 'gaada': 'tidak ada', 'gabisa': 'tidak bisa',
    'yg': 'yang', 'dg': 'dengan', 'dgn': 'dengan', 'utk': 'untuk', 'kpd': 'kepada',
    'udh': 'sudah', 'dah': 'sudah', 'blm': 'belum', 'bgt': 'banget', 'bgett': 'banget',
    'ajg': 'anjing', 'anying': 'anjing', 'kntl': 'kontol', 'bngst': 'bangsat',
    'bgst': 'bangsat', 'kyk': 'kayak', 'kek': 'kayak', 'sprt': 'seperti',
    'tp': 'tapi', 'tpi': 'tapi', 'dr': 'dari', 'sm': 'sama', 'krn': 'karena',
    'klo': 'kalau', 'kalo': 'kalau', 'kl': 'kalau', 'emg': 'memang', 'emang': 'memang',
    'org': 'orang', 'byk': 'banyak', 'banyaaqk': 'banyak', 'brp': 'berapa',
    'dpt': 'dapat', 'byr': 'bayar', 'cm': 'cuma', 'cuman': 'cuma', 'aj': 'saja', 'aja': 'saja',
    'sih': '', 'nih': '', 'tuh': '', 'deh': '', 'dong': '', 'mah': '', 'lah': '', 'kah': ''
}

# 3. Fungsi Text Cleaning & Normalisasi NLP
def clean_text(text):
    text = str(text)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)  # Hapus URL
    text = re.sub(r'@\w+', '', text)                                         # Hapus mention @
    text = re.sub(r'#\w+', '', text)                                         # Hapus hashtag
    text = text.lower()                                                      # Case folding
    text = re.sub(r'[^a-z0-9\s]', '', text)                                  # Hapus tanda baca & emoji
    text = re.sub(r'(.)\1{2,}', r'\1', text)                                 # Normalisasi huruf berulang (gueee -> gue)
    text = re.sub(r'\b(a?w+o?k+)+\b', '', text)                              # Hapus tawa (wkwk, awowkwk)
    
    # Normalisasi kata gaul/singkatan
    words = [slang_dict.get(w, w) for w in text.split()]
    text = re.sub(r'\s+', ' ', ' '.join(words)).strip()
    return text

# 4. Eksekusi Pembersihan
print("[-] Membersihkan karakter kotor, link, emoji, dan normalisasi slang...")
df['Komentar_Bersih'] = df['Komentar'].apply(clean_text)
df = df[df['Komentar_Bersih'] != ""]

# 5. Simpan ke CSV baru
df_final = df[['Komentar_Bersih']]
df_final.to_csv(output_file, index=False, encoding='utf-8')
print(f"[-] Selesai! Data bersih berjumlah {len(df_final)} baris disimpan ke {output_file}")