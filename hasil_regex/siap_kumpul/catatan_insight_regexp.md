# Catatan / Insight Proses RegExp — Mahasewa

## 1. Sumber dan tujuan

RegExp diterapkan pada **442 komentar mentah** di `dataset_komentar_x.csv`
untuk menghapus noise pada teks dan mendeteksi pola kata tertentu.
Pembersihan ini merupakan eksperimen RegExp untuk tugas, bukan perubahan
terhadap dataset 401 komentar yang sudah dipakai dalam pemodelan sentimen.

## 2. Hasil pembersihan teks

- Data awal: **442 komentar**.
- Teks yang masih berisi hasil cleaning RegExp: **432 komentar**.
- Teks menjadi kosong setelah dibersihkan: **10 komentar**, disisihkan dari CSV hasil.
- File yang dikumpulkan: `data_hasil_regexp.csv` (ID sumber + komentar hasil regex).
- Contoh sebelum: `@txtruangpodcast bloon banget🤣`.
- Contoh sesudah: `bloon banget`.

Aturan cleaning: hapus URL dan mention; buang simbol/tanda baca/emoji;
simpan kata hashtag tanpa `#`; ubah ke huruf kecil; kurangi pengulangan
huruf tertentu; normalisasi beberapa singkatan seperti `yg` menjadi `yang`;
dan rapikan spasi. Kata negasi seperti `tidak` atau `bukan` tidak sengaja dihapus.

## 3. Deteksi pola pada data mentah

Angka di bawah ini adalah **jumlah komentar yang cocok dengan pola**:

- `mention`: **413 komentar**
- `url`: **31 komentar**
- `hashtag`: **1 komentar**
- `angka`: **89 komentar**
- `huruf_berulang_3plus`: **26 komentar**
- `tawa`: **36 komentar**
- `negasi`: **83 komentar**
- `tema_demonstrasi`: **37 komentar**
- `tema_mahasiswa_kampus`: **136 komentar**
- `tema_dugaan_bayaran`: **39 komentar**
- `tema_mobilisasi`: **0 komentar**
- `tema_keaslian_identitas`: **10 komentar**
- `tema_pemerintah`: **25 komentar**
- `tema_penampilan`: **34 komentar**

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
- Hasil cleaning **432**, berbeda dari dataset model **401**:
  pipeline model mempunyai proses seleksi data lain (misalnya filter mention),
  sedangkan tugas ini hanya mengolah data mentah dengan RegExp.
- Untuk bukti tambahan, `02_contoh_perbandingan_sebelum_sesudah.csv` menunjukkan
  teks awal, teks hasil, serta indikator pola. Itu berkas audit, bukan berkas
  nomor 2 yang dikumpulkan.
