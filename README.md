# LatihBicara — Real-Time Indonesian Presentation & Interview Practice Coach

Aplikasi web lokal berbasis Python (**FastAPI + WebSocket + Web Audio `AudioWorklet`**) untuk berlatih presentasi dan wawancara berbahasa Indonesia dengan **Real-Time Local Speech Recognition (100% Offline, tanpa External Speech Recognition API)** — dibangun sebagai Final Project mata kuliah **COMP6822001 — Speech Recognition** (School of Computer Science, BINUS University).

---

## Fitur Utama

- **100% Local Real-Time Streaming ASR:** Browser menangkap aliran mikrofon melalui `AudioWorklet` (downsampling real-time ke `16 kHz` mono `Float32` per chunk `100 ms`), mengirimkannya lewat WebSocket ke backend Python lokal, lalu menampilkan transkrip **Final** (terkunci via *LocalAgreement-2* & *silence commit*) serta **Partial** (diperbarui kontinu) dengan *sliding window* terbatas agar latensi tetap stabil pada sesi panjang.
- **Model Fine-Tuned Bahasa Indonesia + Pembanding Eksperimen:**
  - `base-id` *(default)*: `maleo-ai/whisper-base-id` (`ggml-base-id-q8_0.bin`, dijalankan lokal via `pywhispercpp` / `whisper.cpp`, muat ~0,16 dtk, inferensi ~0,71 dtk, RTF ~0,29x di CPU).
  - `base` & `small`: OpenAI Whisper multilingual (`faster-whisper` / CTranslate2 `int8` di CPU) untuk pembanding eksperimen LO-2.
  - Seluruh bobot tersimpan di folder lokal `models/` dan seluruh aset frontend bersifat lokal (tanpa CDN eksternal), sehingga aplikasi berjalan **100% offline** di `http://127.0.0.1:8000`.
- **Live Speaking Pace (WPM) Analyzer:** Kecepatan bicara *rolling window* 20 detik + rata-rata sesi dengan indikator zona Bahasa Indonesia (`< 110` Lambat, `110–150` Ideal, `> 150` Cepat).
- **Live Indonesian Filler Word Detector & Highlighter:** Mendeteksi kata & frasa pengisi khas Bahasa Indonesia (*"apa namanya", "kayak gitu", "ya kan", "kayak", "gitu", "sebenernya", "jadi", "maksudnya", "terus", "anu", "ehm"*, dll.) berbasis *word boundary*, menyorot langsung di area transkrip, serta dapat dikustomisasi lewat dialog **Pengaturan**.
- **Mode Latihan, Ringkasan Sesi & Ekspor:** Mode **Presentasi** dan **Wawancara** dengan prompt acak, ringkasan pasca-sesi + saran latihan, serta unduhan laporan **`.txt`** dan log telemetri **`.json`**.
- **Kuesioner User Testing Terintegrasi (LO-3):** Partisipan dapat langsung mengisi kuesioner skala Likert 1–5 + wawancara terbuka dari tombol **Kuesioner Uji** di kanan atas; data nyata otomatis tersimpan ke `docs/user_testing/user_testing_results.csv` dan direkap ke `docs/user_testing/user_testing_summary.md`.

---

## Arsitektur Sistem (Browser AudioWorklet + Local FastAPI/WebSocket)

1. **Browser Audio Capture (`src/web/static/pcm-worklet.js` & `app.js`):** Menangkap mikrofon pengguna via Web Audio `AudioWorklet`, melakukan downsampling ke `16 kHz` mono `Float32` per `100 ms`, menampilkan live RMS meter, dan mengirim frame biner ke `/ws/stream`.
2. **Local ASR Streaming Backend (`src/web/server.py`, `src/asr/streaming.py`, `src/asr/engine.py`):** Menjaga `StreamingASRProcessor` terisolasi per koneksi WebSocket, menguras antrean chunk agar selalu mengejar real-time, menjalankan RMS Energy Gate + Silero VAD lokal (ONNX), mengeksekusi inferensi lokal `base-id`/`base`/`small` di CPU dengan *thread lock*, serta menerapkan *LocalAgreement-2* + *sliding window trimming*.
3. **Analytics & Export (`src/analytics/`, `src/utils/exporter.py`):** Menghitung live WPM, mendeteksi *filler words* Bahasa Indonesia, mencatat latensi & RTF, serta melayani unduhan `.txt`/`.json` dan penyimpanan feedback nyata.

---

## Instalasi & Cara Menjalankan

### 1. Setup Virtual Environment (Python 3.10–3.12)
```powershell
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Menjalankan Aplikasi Web Lokal LatihBicara
```powershell
.venv\Scripts\python.exe main.py
```
Server berjalan di **`http://127.0.0.1:8000`** dan otomatis membuka browser.
*(Untuk menjalankan tanpa membuka tab browser otomatis: `.venv\Scripts\python.exe main.py --no-browser`.)*

### 3. User Testing Online / Jarak Jauh untuk ≥5 Partisipan (LO-3)
Karena browser mewajibkan **HTTPS** agar mikrofon (`getUserMedia`) aktif pada alamat selain `localhost`, kamu bisa membagikan server lokal laptopmu sementara lewat **Cloudflare Quick Tunnel** (gratis, tanpa akun, inferensi ASR tetap 100% lokal di CPU laptopmu):

1. Jalankan server LatihBicara di terminal pertama:
   ```powershell
   .venv\Scripts\python.exe main.py --no-browser
   ```
2. Jalankan tunnel HTTPS di terminal kedua (jika belum punya `cloudflared`, pasang cepat lewat `winget install Cloudflare.cloudflared`):
   ```powershell
   cloudflared tunnel --url http://127.0.0.1:8000
   ```
3. Bagikan link `https://xxxx.trycloudflare.com` ke minimal **5 teman mahasiswa** (satu per satu agar CPU laptop tetap responsif). Minta mereka menjalankan Task 1 (Wawancara), Task 2 (Presentasi), lalu klik tombol **Kuesioner Uji** di kanan atas.
4. Setiap pengisian otomatis menambah baris `U1..U5` di `docs/user_testing/user_testing_results.csv` dan memperbarui tabel Section 8 di `docs/user_testing/user_testing_summary.md`.

### 4. Eksperimen Teknis LO-2 (Dataset Nyata & Evaluasi Streaming)
```powershell
# Lihat daftar 12 naskah uji (Baseline, E1 Fast Speech, E2 Noise, E3 Code-Switching)
.venv\Scripts\python.exe eval\record_dataset.py --list

# Rekam sampel suara nyata 16 kHz WAV (otomatis menghasilkan eval/manifest.csv)
.venv\Scripts\python.exe eval\record_dataset.py

# Jalankan evaluasi streaming 100% offline lintas model (Baseline + E1–E4)
.venv\Scripts\python.exe eval\evaluate_asr.py --manifest eval\manifest.csv --models base-id base small --offline
```

### 5. Utilitas Verifikasi & Unit Test
```powershell
# Benchmark kecepatan CPU 100% offline
.venv\Scripts\python.exe scripts\verify_phase1.py --benchmark --offline

# Jalankan seluruh unit & integration test (17 tests)
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Struktur Proyek

```text
├── main.py                         # Entry point server web lokal LatihBicara (Uvicorn)
├── PRD.md                          # Product Requirements Document
├── AI_USAGE_LOG.md                 # Log transparansi & verifikasi penggunaan AI (Section 21)
├── requirements.txt                # Dependency Python lokal
├── src/
│   ├── config.py                   # Konfigurasi audio, model, threshold, WPM & filler default
│   ├── audio/stream.py             # Utilitas RMS, resampling & capture lokal (untuk eval/CLI)
│   ├── asr/engine.py               # LocalASREngine (WhisperCppEngine & FasterWhisperEngine)
│   ├── asr/streaming.py            # StreamingASRProcessor (LocalAgreement + trimmer)
│   ├── analytics/fillers.py        # IndonesianFillerDetector (frasa & kata tunggal)
│   ├── analytics/metrics.py        # SessionMetricsTracker (live WPM, P95 latency, RTF)
│   ├── utils/exporter.py           # Ekspor laporan sesi .txt & log telemetri .json
│   └── web/
│       ├── server.py               # Backend FastAPI + WebSocket /ws/stream + /api/feedback
│       └── static/
│           ├── index.html          # Antarmuka web utama + 3 native <dialog> modals
│           ├── styles.css          # Styling responsif dark studio (tanpa CDN eksternal)
│           ├── app.js              # Klien WebSocket, DOM filler highlighter & validasi form
│           └── pcm-worklet.js      # AudioWorklet 16 kHz mono Float32 PCM (chunk 100 ms)
├── scripts/
│   ├── verify_phase1.py            # Utilitas cek mic, benchmark CPU & uji live CLI
│   └── analyze_user_testing.py     # Rekap otomatis hasil kuesioner ≥5 user nyata (LO-3)
├── docs/
│   └── user_testing/               # Protokol uji, lembar observasi, kuesioner & CSV hasil
├── eval/
│   ├── record_dataset.py           # Perekam interaktif 16 kHz WAV (12 naskah: Baseline, E1–E3)
│   ├── evaluate_asr.py             # Evaluator streaming WER, CER, S/D/I, Latency, TTFP, RTF
│   ├── dataset/                    # Folder sampel audio uji .wav
│   └── results/                    # Output evaluasi (CSV, JSON, Markdown report)
└── tests/
    ├── test_streaming.py           # Unit test pipeline streaming & LocalAgreement
    ├── test_analytics.py           # Unit test filler words, WPM & ekspor TXT/JSON
    ├── test_evaluation.py          # Unit test metrik WER/CER, alignment error & evaluator
    └── test_web.py                 # Integration test FastAPI REST, WebSocket & feedback form
```
