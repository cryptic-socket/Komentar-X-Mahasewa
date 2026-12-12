import re
from functools import lru_cache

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

NEGASI = {
    'tidak', 'bukan', 'jangan', 'belum',
    'kurang', 'tanpa', 'tak', 'ga', 'gak', 'gk'
}

FILLER = {
    'yg', 'aja', 'saja', 'kalo', 'klo',
    'kalau', 'udah', 'udh', 'sudah',
    'sih', 'nih', 'tuh', 'nya',
    'bgt', 'banget', 'sama', 'pas',
    'dah', 'kan', 'ya', 'yah'
}


# 1. CLEANING
def clean_text_asli(text):
    text = str(text)

    text = re.sub(
        r'http\S+|www\S+|https\S+',
        '',
        text,
        flags=re.MULTILINE
    )

    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#\w+', '', text)
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'(.)\1{2,}', r'\1', text)
    text = re.sub(r'\b(a?w+o?k+)+\b', '', text)

    words = [
        SLANG.get(word, word)
        for word in text.split()
    ]

    return re.sub(
        r'\s+', ' ', ' '.join(words)
    ).strip()


# 2. STOPWORD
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

    return (bawaan - NEGASI) | FILLER


def proses_nlp_asli(text):
    stopwords = ambil_stopwords()

    return ' '.join(
        kata for kata in str(text).lower().split()
        if kata not in stopwords
    )


# 3. STEMMING
@lru_cache(maxsize=1)
def ambil_stemmer():
    from Sastrawi.Stemmer.StemmerFactory import (
        StemmerFactory
    )

    return StemmerFactory().create_stemmer()


@lru_cache(maxsize=20000)
def stem_kata(kata):
    return ambil_stemmer().stem(kata)


def proses_nlp_dengan_stemming(text):
    tanpa_stemming = proses_nlp_asli(text)

    return ' '.join(
        stem_kata(kata)
        for kata in tanpa_stemming.split()
    )


# 4. PREPROCESSING KOMENTAR BARU
def dari_komentar_mentah(text):
    teks_bersih = clean_text_asli(text)

    teks_final = proses_nlp_dengan_stemming(
        teks_bersih
    )

    return teks_bersih, teks_final
