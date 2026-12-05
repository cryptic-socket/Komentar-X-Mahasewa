import os
import pandas as pd
from playwright.sync_api import sync_playwright

# Target URL sesuai permintaan
TARGET_URL = "https://x.com/txtruangpodcast/status/2115707648137933260"
TARGET_TWEET_ID = TARGET_URL.split("/")[-1]

# Set untuk menyimpan komentar unik
comments_set = set()

def extract_text_from_json(json_data):
    """
    Fungsi rekursif untuk mengambil komentar ('full_text') dari JSON GraphQL X,
    sekaligus mengecualikan teks tweet utama agar tidak ikut tercampur.
    """
    if isinstance(json_data, dict):
        # Lewati jika objek adalah tweet utama/induk
        if json_data.get("rest_id") == TARGET_TWEET_ID:
            return

        for key, value in json_data.items():
            if key == "full_text" and isinstance(value, str):
                if len(value.strip()) > 5 and value not in comments_set:
                    comments_set.add(value)
                    print(f"[+] Tertangkap ({len(comments_set)}): {value[:50]}...")
            else:
                extract_text_from_json(value)
    elif isinstance(json_data, list):
        for item in json_data:
            extract_text_from_json(item)

def handle_response(response):
    """Event listener yang terpicu setiap kali ada network response"""
    if "TweetDetail" in response.url and response.request.method == "GET":
        try:
            data = response.json()
            extract_text_from_json(data)
        except Exception:
            pass

def main():
    state_file = "state_2.json" if os.path.exists("state_2.json") else "state.json"

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=False,
            channel="chrome",
            args=["--disable-blink-features=AutomationControlled"]
        )

        context = browser.new_context(
            storage_state=state_file,
            ignore_https_errors=True
        )
        page = context.new_page()

        # 1. Daftarkan event listener
        page.on("response", handle_response)

        # 2. Buka postingan target
        print("[-] Membuka URL target...")
        page.goto(TARGET_URL, timeout=60000, wait_until="domcontentloaded")
        page.wait_for_timeout(5000)

        # 3. Loop Scrolling untuk memicu lazy-loading
        print("[-] Memulai scrolling untuk intercept JSON...")
        for i in range(70):
            page.keyboard.press("End")
            page.wait_for_timeout(2500)

            if len(comments_set) >= 1100:
                print("[-] Target 1.1k komentar tercapai!")
                break

        # 4. Simpan dataset
        print(f"[-] Total komentar unik yang didapat: {len(comments_set)}")
        df = pd.DataFrame(list(comments_set), columns=['Komentar'])
        df.to_csv("dataset_komentar_x_2.csv", index=False, encoding='utf-8')
        print("[-] Dataset berhasil disimpan ke dataset_komentar_x_2.csv")

        browser.close()

if __name__ == "__main__":
    main()