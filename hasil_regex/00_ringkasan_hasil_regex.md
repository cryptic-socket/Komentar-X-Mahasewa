# Ringkasan penerapan Regex — Proyek Mahasewa

- Dataset mentah: **442 komentar**.
- Dataset berlabel: **401 komentar**.
- Hasil pembersihan regex yang masih berisi teks: **432 komentar**.
- Menjadi kosong dan tidak dimasukkan ke CSV hasil regex siap-kumpul: **10 komentar**.
- CSV siap-kumpul berisi **2 kolom saja**: `ID_Data_Mentah` dan `Komentar_Hasil_Regex`.
- Bukti sebelum–sesudah disimpan terpisah pada `02_contoh_perbandingan_sebelum_sesudah.csv`.
- Mengandung teks `@txtruangpodcast` pada mentah: **412** (pemeriksaan literal, bukan semua jenis mention).
- URL pada mentah terdeteksi di **31 komentar**.
- Mention jenis apa pun terdeteksi di **413 komentar**.
- Negasi pada komentar berlabel: **80 komentar**.
- Pemilihan contoh audit: **semua 14 pola** dalam `PATTERNS`, maksimal 4 contoh/pola jika ditemukan.
- Mobilisasi dipisah dari dugaan bayaran: pengerahan massa tidak otomatis menunjukkan pembayaran.

## Indikator tema pada 401 komentar

- tema_mahasiswa_kampus: **132 komentar**
- tema_dugaan_bayaran: **38 komentar**
- tema_demonstrasi: **34 komentar**
- tema_penampilan: **34 komentar**
- tema_pemerintah: **24 komentar**
- tema_keaslian_identitas: **9 komentar**
- tema_mobilisasi: **0 komentar**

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
