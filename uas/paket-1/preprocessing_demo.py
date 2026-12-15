import re
from functools import lru_cache

# Kamus normalisasi kata gaul/singkatan ke bentuk baku.
# Partikel pengisi ('sih', 'nih', 'tuh', dll.) diubah jadi string kosong ('') agar terhapus.
SLANG = {
    'ga': 'tidak', 'gak': 'tidak', 'gk': 'tidak',
    'ngga': 'tidak', 'nggak': 'tidak',
    'gada': 'tidak ada', 'gaada': 'tidak ada',
    'gabisa': 'tidak bisa',
    'yg': 'yang', 'dg': 'dengan', 'dgn': 'dengan',
    'utk': 'untuk', 'kpd': 'kepada',
    'udh': 'sudah', 'dah': 'sudah', 'blm': 'belum',
    'bgt': 'banget', 'bgett': 'banget',
    'ajg': 'anjing', 'anying': 'anjing',
    'kntl': 'kontol', 'bngst': 'bangsat',
    'bgst': 'bangsat', 'kyk': 'kayak',
    'kek': 'kayak', 'sprt': 'seperti',
    'tp': 'tapi', 'tpi': 'tapi', 'dr': 'dari',
    'sm': 'sama', 'krn': 'karena',
    'klo': 'kalau', 'kalo': 'kalau',
    'kl': 'kalau', 'emg': 'memang',
    'emang': 'memang', 'org': 'orang',
    'byk': 'banyak', 'banyaaqk': 'banyak',
    'brp': 'berapa', 'dpt': 'dapat',
    'byr': 'bayar', 'cm': 'cuma',
    'cuman': 'cuma', 'aj': 'saja',
    'aja': 'saja',
    'sih': '', 'nih': '', 'tuh': '',
    'deh': '', 'dong': '', 'mah': '',
    'lah': '', 'kah': ''
}

# Daftar kata negasi (penyangkalan) yang WAJIB dipertahankan saat stopword removal.
# Jika dihapus, kalimat seperti "tidak percaya" bisa berbalik makna menjadi "percaya".
NEGASI = {
    'tidak', 'bukan', 'jangan', 'belum',
    'kurang', 'tanpa', 'tak', 'ga', 'gak', 'gk'
}

# Kata pengisi tambahan yang dianggap tidak membawa makna sentimen sehingga ikut dibuang.
FILLER = {
    'yg', 'aja', 'saja', 'kalo', 'klo',
    'kalau', 'udah', 'udh', 'sudah',
    'sih', 'nih', 'tuh', 'nya',
    'bgt', 'banget', 'sama', 'pas',
    'dah', 'kan', 'ya', 'yah'
}


# 1. CLEANING
def clean_text_asli(text):
    # Pastikan input berupa teks string
    text = str(text)

    # Hapus tautan/URL (http, https, www)
    text = re.sub(
        r'http\S+|www\S+|https\S+',
        '',
        text,
        flags=re.MULTILINE
    )

    # Hapus mention (@username) dan hashtag (#topik)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#\w+', '', text)
    # Seragamkan semua huruf menjadi huruf kecil
    text = text.lower()
    # Hapus tanda baca, emoji, dan simbol selain huruf kecil, angka, dan spasi
    text = re.sub(r'[^a-z0-9\s]', '', text)
    # (.) = tangkap karakter apa saja; \1{2,} = diikuti karakter yang sama min 2x lagi (total >= 3x berulang).
    # Diganti r'\1' artinya dipadatkan jadi 1 huruf saja (mis. "bangeeeet" -> "banget", "gueee" -> "gue").
    text = re.sub(r'(.)\1{2,}', r'\1', text)
    # Hapus kata tawa berpola awok/wkwk (mis. "wkwk", "aawokoawoka")
    text = re.sub(r'\b(a?w+o?k+)+\b', '', text)

    # Ganti kata singkatan/gaul sesuai kamus SLANG; jika tidak ada di kamus, biarkan apa adanya
    words = [
        SLANG.get(word, word)
        for word in text.split()
    ]

    # Gabungkan kembali kata dan rapikan spasi ganda menjadi satu spasi
    return re.sub(
        r'\s+', ' ', ' '.join(words)
    ).strip()


# 2. STOPWORD
# @lru_cache(maxsize=1) menyimpan daftar stopword di memori agar hanya dimuat sekali
@lru_cache(maxsize=1)
def ambil_stopwords():
    try:
        from Sastrawi.StopWordRemover.StopWordRemoverFactory import (
            StopWordRemoverFactory
        )
    except ImportError as exc:
        raise RuntimeError(
            'Sastrawi belum terpasang. '
            'Jalankan: py -m pip install Sastrawi'
        ) from exc

    bawaan = set(
        StopWordRemoverFactory().get_stop_words()
    )

    # Rumus himpunan: buang kata NEGASI dari daftar stopword bawaan, lalu tambahkan FILLER
    return (bawaan - NEGASI) | FILLER


def proses_nlp_asli(text):
    stopwords = ambil_stopwords()

    # Hapus semua kata yang termasuk stopword (tanpa mengubah ke kata dasar/stemming)
    return ' '.join(
        kata for kata in str(text).lower().split()
        if kata not in stopwords
    )


# 3. STEMMING
# Cache stemmer agar objek Sastrawi tidak dibuat berulang kali
@lru_cache(maxsize=1)
def ambil_stemmer():
    from Sastrawi.Stemmer.StemmerFactory import (
        StemmerFactory
    )

    return StemmerFactory().create_stemmer()


# Simpan hasil stemming hingga 20.000 kata unik agar proses jauh lebih cepat
@lru_cache(maxsize=20000)
def stem_kata(kata):
    return ambil_stemmer().stem(kata)


def proses_nlp_dengan_stemming(text):
    # Jalankan stopword removal dulu, lalu ubah setiap kata ke kata dasarnya
    tanpa_stemming = proses_nlp_asli(text)

    return ' '.join(
        stem_kata(kata)
        for kata in tanpa_stemming.split()
    )


# 4. PREPROCESSING KOMENTAR BARU
def dari_komentar_mentah(text):
    # Mengembalikan dua versi: teks setelah cleaning ringan & teks final siap masuk model
    teks_bersih = clean_text_asli(text)

    teks_final = proses_nlp_dengan_stemming(
        teks_bersih
    )

    return teks_bersih, teks_final
