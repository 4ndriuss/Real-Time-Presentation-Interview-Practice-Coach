"""Entry point aplikasi Web Lokal LatihBicara (COMP6822001 — Speech Recognition).

Penggunaan:
    python main.py
    python main.py --host 0.0.0.0 --port 8000
    python main.py --no-browser
"""

from __future__ import annotations

import argparse
import threading
import time
import webbrowser

import uvicorn


def _open_browser_delayed(url: str, delay_sec: float = 1.2) -> None:
    time.sleep(delay_sec)
    webbrowser.open(url)


def main() -> None:
    parser = argparse.ArgumentParser(description="Jalankan server web lokal LatihBicara")
    parser.add_argument("--host", default="127.0.0.1", help="Host bind server (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port server lokal (default: 8000)")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Jangan otomatis membuka browser saat server dimulai",
    )
    args = parser.parse_args()

    url = f"http://127.0.0.1:{args.port}"
    print("=" * 68)
    print("  LatihBicara — Local Real-Time Indonesian Speaking Practice Coach")
    print("=" * 68)
    print(f"  Akses lokal   : {url}")
    print("  Inferensi ASR : 100% Lokal di CPU (Tanpa External ASR API)")
    print("  User Testing  : Buka menu 'Kuesioner Uji' di kanan atas UI, atau")
    print("                  bagikan via tunnel HTTPS (mis. cloudflared) untuk")
    print("                  pengujian jarak jauh oleh >=5 partisipan mahasiswa.")
    print("=" * 68)

    if not args.no_browser:
        threading.Thread(target=_open_browser_delayed, args=(url,), daemon=True).start()

    uvicorn.run("src.web.server:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
