import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

# 1. Load Data
input_file = "dataset_berlabel_2.csv" if os.path.exists("dataset_berlabel_2.csv") else "dataset_berlabel.csv"
print(f"[-] Membaca {input_file}...")
df = pd.read_csv(input_file)

kolom_teks = 'Komentar_Bersih' if 'Komentar_Bersih' in df.columns else 'Komentar_Final_AI'
df = df.dropna(subset=[kolom_teks, 'Label'])

X = df[kolom_teks]
y = df['Label']

# 2. Split Data (80:20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Gabungan TF-IDF Kata (min_df=1) + TF-IDF Karakter (menangkap imbuhan & typo)
vectorizer = FeatureUnion([
    ('word', TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
    ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2, sublinear_tf=True))
])

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 4. Pelatihan LinearSVC dengan Regularisasi Optimal (C=0.5)
model = LinearSVC(C=0.5, class_weight='balanced', random_state=42, dual='auto')
model.fit(X_train_vec, y_train)

# 5. Evaluasi
y_pred = model.predict(X_test_vec)
akurasi = accuracy_score(y_test, y_pred)

print(f"\n[+] Akurasi Model: {akurasi * 100:.2f}%")
print("\n[+] Laporan Klasifikasi Lengkap:")
print(classification_report(y_test, y_pred, zero_division=0))