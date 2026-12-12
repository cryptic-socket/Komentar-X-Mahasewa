import os
import re
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer

REGEX_TAWA = re.compile(
    r"\b(?:(?:w+k+){2,}|(?:k+w+){2,}|(?:h+[aeiuo]){2,}h*|(?:x+i){2,}x*|a+w+[io]?k+(?:w*o*k+)*|l+o+l+|l+m+a+o+)\b",
    flags=re.IGNORECASE,
)

REGEX_EMOJI = re.compile(
    r"[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F900-\U0001F9FF\U0001FA70-\U0001FAFF\U00002600-\U000027BF]|(?::v|:\)|:\(|:D|:'\(|T_T|-_-)",
    flags=re.UNICODE,
)


def cari_file_dataset(dir_paket, dir_uas):
    kandidat_path = [
        os.path.join(dir_uas, "data", "processed", "dataset_401_label_gabungan.csv"),
        os.path.join(dir_paket, "data", "processed", "dataset_401_label_gabungan.csv"),
        os.path.join(dir_uas, "paket-1", "hasil", "dataset_401_label_gabungan.csv"),
        os.path.join(dir_uas, "dataset_401_label_gabungan.csv"),
        os.path.join(dir_paket, "dataset_401_label_gabungan.csv"),
    ]
    for path in kandidat_path:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("File dataset_401_label_gabungan.csv tidak ditemukan di folder uas.")


def ekstrak_top_bigram(teks_series, top_n=20):
    korpus = teks_series.dropna().astype(str).tolist()
    if not korpus:
        return pd.DataFrame(columns=["peringkat", "bigram", "frekuensi"])

    vectorizer = CountVectorizer(ngram_range=(2, 2))
    matriks = vectorizer.fit_transform(korpus)

    total_frekuensi = matriks.sum(axis=0).A1
    daftar_bigram = vectorizer.get_feature_names_out()

    hasil = (
        pd.DataFrame({"bigram": daftar_bigram, "frekuensi": total_frekuensi})
        .sort_values(by=["frekuensi", "bigram"], ascending=[False, True])
        .head(top_n)
        .reset_index(drop=True)
    )
    hasil.insert(0, "peringkat", hasil.index + 1)
    return hasil


def buat_grafik_bigram(df_negatif, df_netral, path_gambar):
    os.makedirs(os.path.dirname(path_gambar), exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(15, 8), dpi=300)
    konfigurasi = [
        (axes[0], df_negatif, "Top 20 Bigram - Kelas Negatif", "#1F1F1F"),
        (axes[1], df_netral, "Top 20 Bigram - Kelas Netral", "#757575"),
    ]

    for ax, data_kelas, judul, warna in konfigurasi:
        data_plot = data_kelas.iloc[::-1]
        bars = ax.barh(data_plot["bigram"], data_plot["frekuensi"], color=warna)
        ax.set_title(judul, fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel("Frekuensi Kemunculan", fontsize=10)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        batas_x = data_plot["frekuensi"].max() * 1.15 if not data_plot.empty else 1
        ax.set_xlim(0, batas_x)

        for bar in bars:
            nilai = bar.get_width()
            ax.text(
                nilai + (batas_x * 0.015),
                bar.get_y() + bar.get_height() / 2,
                f"{int(nilai)}",
                va="center",
                ha="left",
                fontsize=9,
            )

    plt.suptitle(
        "Perbandingan Top 20 Bigram per Kelas Sentimen (Komentar_Final_AI)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(path_gambar, bbox_inches="tight")
    plt.close(fig)


def hitung_statistik_teks(df, kolom_bersih="Komentar_Bersih", kolom_final="Komentar_Final_AI", kolom_label="Label_Final"):
    ringkasan = []

    for kelas in ["Negatif", "Netral"]:
        subset = df[df[kolom_label].astype(str).str.strip().str.lower() == kelas.lower()]
        teks_bersih = subset[kolom_bersih].fillna("").astype(str)
        teks_final = subset[kolom_final].fillna("").astype(str)
        total = len(teks_bersih)

        karakter_bersih = teks_bersih.str.len()
        kata_bersih = teks_bersih.str.split().str.len()
        karakter_final = teks_final.str.len()
        kata_final = teks_final.str.split().str.len()

        hitung_tawa = teks_bersih.apply(lambda x: len(REGEX_TAWA.findall(x)))
        hitung_emoji = teks_bersih.apply(lambda x: len(REGEX_EMOJI.findall(x)))

        ringkasan.append(
            {
                "kelas": kelas,
                "jumlah_komentar": total,
                "rata_karakter_bersih": round(karakter_bersih.mean(), 2) if total else 0.0,
                "rata_karakter_final_ai": round(karakter_final.mean(), 2) if total else 0.0,
                "rata_kata_bersih": round(kata_bersih.mean(), 2) if total else 0.0,
                "rata_kata_final_ai": round(kata_final.mean(), 2) if total else 0.0,
                "total_kemunculan_tawa": int(hitung_tawa.sum()),
                "komentar_bertawa": int((hitung_tawa > 0).sum()),
                "persen_komentar_bertawa": round((hitung_tawa > 0).mean() * 100, 2) if total else 0.0,
                "total_kemunculan_emoji": int(hitung_emoji.sum()),
                "komentar_beremoji": int((hitung_emoji > 0).sum()),
                "persen_komentar_beremoji": round((hitung_emoji > 0).mean() * 100, 2) if total else 0.0,
            }
        )

    return pd.DataFrame(ringkasan)


def bandingkan_bigram_kolom(df_negatif, df_netral, kolom_bersih="Komentar_Bersih", kolom_final="Komentar_Final_AI"):
    hasil_perbandingan = []

    for nama_kelas, data_kelas in [("Negatif", df_negatif), ("Netral", df_netral)]:
        bg_bersih = ekstrak_top_bigram(data_kelas[kolom_bersih], top_n=20).rename(
            columns={"bigram": "bigram_komentar_bersih", "frekuensi": "frek_bersih"}
        )
        bg_final = ekstrak_top_bigram(data_kelas[kolom_final], top_n=20).rename(
            columns={"bigram": "bigram_komentar_final_ai", "frekuensi": "frek_final_ai"}
        )

        gabung = pd.merge(bg_bersih, bg_final, on="peringkat", how="outer")
        gabung.insert(0, "kelas", nama_kelas)
        hasil_perbandingan.append(gabung)

    return pd.concat(hasil_perbandingan, ignore_index=True)


def jalankan_analisis_bigram(
    input_path=None,
    kolom_label="Label_Final",
    kolom_bersih="Komentar_Bersih",
    kolom_final="Komentar_Final_AI",
):
    dir_paket = os.path.dirname(os.path.abspath(__file__))
    dir_uas = os.path.dirname(dir_paket)

    if input_path is None:
        input_path = cari_file_dataset(dir_paket, dir_uas)

    output_table_path = os.path.join(dir_paket, "outputs", "tables", "top_bigram_per_kelas.csv")
    output_stat_path = os.path.join(dir_paket, "outputs", "tables", "statistik_linguistik_per_kelas.csv")
    output_compare_path = os.path.join(dir_paket, "outputs", "tables", "perbandingan_bersih_vs_final_ai.csv")
    output_figure_path = os.path.join(dir_paket, "outputs", "figures", "bigram_per_kelas.png")

    df = pd.read_csv(input_path)
    jumlah_awal = len(df)

    df_dua_kolom = df.drop_duplicates(subset=[kolom_final, kolom_bersih])
    if len(df_dua_kolom) == 399:
        df = df_dua_kolom.reset_index(drop=True)
    else:
        df = df.drop_duplicates(subset=[kolom_final]).reset_index(drop=True)

    df_negatif = df[df[kolom_label].astype(str).str.strip().str.lower() == "negatif"]
    df_netral = df[df[kolom_label].astype(str).str.strip().str.lower() == "netral"]

    bigram_negatif = ekstrak_top_bigram(df_negatif[kolom_final], top_n=20)
    bigram_negatif.insert(0, "kelas", "Negatif")

    bigram_netral = ekstrak_top_bigram(df_netral[kolom_final], top_n=20)
    bigram_netral.insert(0, "kelas", "Netral")

    hasil_bigram = pd.concat([bigram_negatif, bigram_netral], ignore_index=True)

    os.makedirs(os.path.dirname(output_table_path), exist_ok=True)
    hasil_bigram.to_csv(output_table_path, index=False)

    buat_grafik_bigram(bigram_negatif, bigram_netral, output_figure_path)

    hasil_statistik = hitung_statistik_teks(df, kolom_bersih, kolom_final, kolom_label)
    hasil_statistik.to_csv(output_stat_path, index=False)

    hasil_perbandingan = bandingkan_bigram_kolom(df_negatif, df_netral, kolom_bersih, kolom_final)
    hasil_perbandingan.to_csv(output_compare_path, index=False)

    print(f"Data awal: {jumlah_awal} baris -> Data unik: {len(df)} baris")
    print("\n=== STATISTIK LINGUISTIK (KOMENTAR_BERSIH VS KOMENTAR_FINAL_AI) ===")
    print(hasil_statistik.to_string(index=False))
    print("\n=== PERBANDINGAN TOP 10 BIGRAM (BERSIH VS FINAL_AI) ===")
    print(hasil_perbandingan[hasil_perbandingan["peringkat"] <= 10].to_string(index=False))
    print(f"\nTabel bigram utama tersimpan di   : {output_table_path}")
    print(f"Tabel statistik tersimpan di      : {output_stat_path}")
    print(f"Tabel perbandingan tersimpan di   : {output_compare_path}")
    print(f"Grafik bigram utama tersimpan di  : {output_figure_path}")

    return hasil_bigram, hasil_statistik, hasil_perbandingan


if __name__ == "__main__":
    jalankan_analisis_bigram()