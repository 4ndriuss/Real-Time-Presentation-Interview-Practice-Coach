# Product Requirements Document (PRD)
# LatihBicara — Real-Time Indonesian Presentation & Interview Practice Coach

| Atribut | Detail |
| :--- | :--- |
| **Nama Produk** | **LatihBicara** (*Real-Time Indonesian Presentation & Interview Practice Coach*) |
| **Mata Kuliah** | COMP6822001 — Speech Recognition (Final Project, 2026/2027) |
| **Institusi** | School of Computer Science, BINUS University |
| **Platform** | Local Web Application (Python `FastAPI` + `WebSocket` + Browser `AudioWorklet`) |
| **Target Hardware** | Laptop/PC **CPU-Only** (tanpa GPU NVIDIA/CUDA) |
| **Bahasa Utama** | Bahasa Indonesia (mendukung *code-switching* istilah teknis Bahasa Inggris) |
| **Kebijakan ASR** | **100% Local Inference** (tanpa external Speech Recognition API) |
| **Versi Dokumen** | 2.0 (Migrasi antarmuka dari desktop `CustomTkinter` ke Local Web App & penambahan model `base-id`) |

---

## 1. Ringkasan Eksekutif

**LatihBicara** adalah aplikasi web lokal berbasis Python (**FastAPI + WebSocket**) yang membantu mahasiswa berlatih presentasi dan wawancara berbahasa Indonesia secara mandiri dengan memanfaatkan **Real-Time Local Speech Recognition**. Saat pengguna berbicara di depan mikrofon browser (`AudioWorklet`), sistem secara kontinu menangkap aliran audio `16 kHz`, mengirimkannya ke backend lokal di CPU untuk diproses oleh model ASR open-source lokal (`maleo-ai/whisper-base-id` via `whisper.cpp` GGML `q8_0` sebagai default, serta `faster-whisper` `base`/`small` `int8` sebagai pembanding), dan menampilkan **transkrip parsial yang terus diperbarui dengan latensi rendah**, disertai umpan balik langsung berupa **kecepatan bicara (*Words Per Minute / WPM*)** dan **deteksi *filler words* khas Bahasa Indonesia**.

Proyek ini dirancang untuk memenuhi seluruh capaian pembelajaran (*Learning Outcomes*) COMP6822001 (LO-1 s.d. LO-4) serta menghasilkan dua deliverables utama:
1. **Working Real-Time Application** (aplikasi desktop lokal siap pakai + *evaluation toolkit* untuk eksperimen teknis).
2. **Technical Report** (mencakup fundamental ASR, desain sistem, implementasi, eksperimen teknis terukur, *user testing* pada minimal 5 pengguna nyata, analisis kekuatan/kelemahan, serta *AI Usage Log & Declaration*).

---

## 2. Latar Belakang & Definisi Masalah Nyata

### 2.1 Target Pengguna (*Real Target Users*)
**Mahasiswa sarjana (*undergraduate students*)**, khususnya mahasiswa Computer Science/IT yang sedang mempersiapkan:
- Presentasi kelas atau demo proyek kuliah berbahasa Indonesia;
- Seminar proposal atau sidang tugas akhir;
- Wawancara magang (*internship*) atau kerja berbahasa Indonesia.

Target pengguna ini bersifat konkret, mudah diakses, dan akan dilibatkan secara langsung dalam pengujian nyata (*user testing* minimal 5 partisipan).

### 2.2 Permasalahan Pengguna (*User Problem*)
Saat berlatih berbicara secara mandiri sebelum presentasi atau wawancara, mahasiswa sering menghadapi beberapa kendala:
1. **Tidak sadar tempo bicara:** Saat gugup, pembicara cenderung berbicara terlalu cepat (>160 WPM) sehingga pesan sulit dicerna audiens, atau terlalu lambat dan terputus-putus.
2. **Kebiasaan *filler words* yang tidak disadari:** Penggunaan kata pengisi khas Bahasa Indonesia (*"kayak", "gitu", "apa namanya", "sebenernya", "maksudnya", "jadi", "terus", "anu", "ehm"*) mengurangi kesan profesional dan kejelasan penyampaian.
3. **Kurangnya umpan balik instan terhadap artikulasi:** Metode latihan tradisional (merekam suara/video lalu memutar ulang) bersifat pasca-fakta (*post-hoc*) dan memakan waktu, sehingga pengguna tidak bisa mengoreksi ritme atau kejelasan bicara *pada saat latihan berlangsung*.

### 2.3 Solusi yang Diusulkan (*Proposed Solution*)
Membangun aplikasi desktop lokal **LatihBicara** yang memberikan umpan balik *real-time* selama pengguna berbicara:
- **Live Streaming Transcription:** Menampilkan kata demi kata secara langsung (*partial* → *final*) agar pengguna bisa melihat seberapa jelas artikulasinya tertangkap sistem.
- **Live WPM Gauge:** Menampilkan kecepatan bicara aktual dan status zona (*Lambat / Ideal / Cepat*) secara langsung.
- **Live Filler Word Highlighting & Counter:** Menyorot otomatis kata pengisi Bahasa Indonesia di layar transkrip dan menghitung frekuensinya secara langsung.
- **Post-Session Summary & Export:** Menyediakan rangkuman sesi untuk refleksi pribadi sekaligus menyimpan log transkrip dan latensi.

### 2.4 Skenario Penggunaan (*Usage Scenarios*)
- **Skenario A — Latihan Presentasi / Demo Proyek (2–5 menit):** Mahasiswa membuka aplikasi di kamar/ruang belajar, memilih mode Presentasi, lalu berlatih menjelaskan slide. Saat indikator WPM berubah merah (*Terlalu Cepat*) atau penghitung *filler words* meningkat, mahasiswa langsung memperlambat tempo dan memperbaiki penyampaian.
- **Skenario B — Latihan Wawancara Kerja/Magang (1–3 menit):** Mahasiswa memilih contoh pertanyaan wawancara (misal *"Ceritakan tentang diri Anda"* atau *"Jelaskan proyek tersulit yang pernah Anda kerjakan"*), menjawab secara lisan sambil memantau transkrip *live* dan meninjau hasil ringkasan setelah selesai.

---

## 3. Tujuan Proyek & Pemetaan Rubrik Penilaian

| Learning Outcome | Bobot | Target Capaian dalam Proyek |
| :--- | :---: | :--- |
| **LO-1:** Fundamentals of Speech Recognition | 15% | Menjelaskan konsep ASR, representasi sinyal (16 kHz PCM, Mel-spectrogram), arsitektur Transformer Encoder-Decoder Whisper, kuantisasi `int8` (CTranslate2), VAD, serta mekanisme *streaming window* dan limitasinya. |
| **LO-2:** Experimental Workflow & Technical Evaluation | 20% | Merancang dan menjalankan eksperimen sistematis & *reproducible* (Baseline vs beberapa kondisi eksperimen) dengan metrik **WER** ($\frac{S+D+I}{N}$), *latency*, **RTF**, serta *Error Analysis* mendalam. |
| **LO-3:** System Analysis & User Evaluation | 20% | Menguji aplikasi pada **minimal 5 target user nyata**, mengumpulkan data kuantitatif & kualitatif, lalu mengaitkan hasil *user testing* dengan hasil eksperimen teknis untuk merumuskan kelebihan, kelemahan, dan perbaikan. |
| **LO-4:** Real-Time Application & Real-World Problem | 35% (30% + 5%) | Membangun aplikasi desktop real-time lokal yang stabil di CPU, rendah latensi, menghasilkan transkrip *partial* & *updated*, dan benar-benar menjawab masalah target pengguna. |
| **AI Usage, Verification & Reflection** | 10% | Mendokumentasikan penggunaan AI secara transparan dalam *AI Usage Log*, memverifikasi setiap saran AI secara empiris/teknis, dan menyertakan *AI Usage Declaration*. |

---

## 4. Ruang Lingkup (*Scope*)

### 4.1 Termasuk dalam Ruang Lingkup (*In-Scope*)
- Aplikasi web lokal (`FastAPI` + `WebSocket` + HTML/CSS/JS tanpa CDN eksternal) yang berjalan di browser Windows/Linux/macOS (CPU-only) dan dapat dibagikan sementara via tunnel HTTPS saat *remote user testing*.
- Pengambilan audio mikrofon secara *continuous streaming* via Web Audio `AudioWorklet` (downsampling real-time ke 16 kHz, mono, chunk 100 ms).
- Inferensi Speech Recognition **100% lokal** di CPU menggunakan `pywhispercpp` (`maleo-ai/whisper-base-id` `q8_0`, default) dan `faster-whisper` (`base` & `small`, `compute_type="int8"`) untuk eksperimen perbandingan.
- Tampilan transkrip *real-time* yang membedakan teks **Final** (stabil) dan **Partial** (sedang diperbarui).
- Analitik bicara *real-time*: Rolling WPM + Session WPM, deteksi & sorotan *filler words* Bahasa Indonesia (dengan daftar yang dapat dikustomisasi), durasi sesi, dan indikator *mic level*.
- Telemetri sistem *real-time*: status proses, *inference latency*, *end-to-end update latency*, dan *Real-Time Factor (RTF)*.
- Fitur ringkasan pasca-sesi, ekspor hasil ke `.txt` dan `.json`, serta formulir kuesioner *User Testing* terintegrasi.
- Skrip evaluasi teknis terpisah (`eval/evaluate_asr.py`) dan perekam dataset (`eval/record_dataset.py`) untuk menghitung WER, S/D/I, Latency, TTFP, dan RTF secara *reproducible*.

### 4.2 Di Luar Ruang Lingkup (*Out-of-Scope*)
- Penggunaan External Speech Recognition API (Google STT, Azure Speech, Amazon Transcribe, OpenAI API, AssemblyAI, dll.) — **dilarang mutlak**.
- Evaluasi semantik/kualitas isi jawaban menggunakan cloud LLM.
- *Speaker diarization* multi-pembicara (fokus pada 1 pengguna latihan mandiri).
- Analisis ekspresi wajah/bahasa tubuh berbasis kamera (webcam).
- Aplikasi mobile native (Android/iOS) atau hosting cloud publik berbayar (inferensi selalu berjalan lokal di CPU laptop).

---

## 5. Kebutuhan Fungsional (*Functional Requirements*)

### FR-01: Continuous Real-Time Audio Streaming
- Sistem **harus** menangkap input audio dari mikrofon secara kontinu pada sample rate `16.000 Hz`, mono, format `float32` dalam potongan kecil (`100 ms` / 1.600 sampel per chunk).
- Pengguna dapat memilih perangkat mikrofon input yang tersedia di sistem sebelum memulai sesi.
- Aplikasi menampilkan *live audio level meter* (RMS bar) sebagai umpan balik visual bahwa mikrofon aktif dan menerima suara.

### FR-02: Local Real-Time ASR Inference & Stabilization
- Sistem **harus** memproses aliran audio secara berkala saat pengguna masih berbicara tanpa menunggu tombol *Stop* ditekan.
- Mendukung pemilihan model lokal (`base` dan `small`) dengan parameter default optimal untuk CPU (`compute_type="int8"`, `beam_size=1`, `language="id"`).
- Menggunakan **Energy/VAD Gate** agar inferensi tidak berjalan saat ruangan hening (menghemat CPU sekaligus mencegah halusinasi teks Whisper saat diam).
- Menggunakan mekanisme **Sliding Window + Prefix Stabilization (LocalAgreement)**:
  - Kata yang telah konsisten pada dua siklus inferensi berturut-turut, atau muncul sebelum jeda hening (≥ 0,8 detik), dikunci menjadi **Final Transcript**.
  - Kata terbaru yang masih berada di ujung ucapan ditampilkan segera sebagai **Partial Transcript** (diperbarui kontinu).
  - Saat pengguna berbicara terus-menerus tanpa jeda melebihi batas buffer (maksimal 8–10 detik), sistem memotong (*trim*) bagian audio yang sudah dikunci berdasarkan *word timestamps* agar waktu inferensi tetap konstan (*bounded*) dan tidak melambat seiring durasi bicara.

### FR-03: Live Speaking Pace (WPM) Analyzer
- Menghitung kecepatan bicara (*Words Per Minute*) secara real-time berbasis **rolling window** (misal 20 detik terakhir) dan **rata-rata keseluruhan sesi**.
- Menampilkan kategori zona kecepatan bicara Bahasa Indonesia:
  - **Terlalu Lambat:** `< 110 WPM` (warna kuning/amber)
  - **Ideal:** `110 – 150 WPM` (warna hijau)
  - **Terlalu Cepat:** `> 150 WPM` (warna merah)

### FR-04: Live Indonesian Filler Word Detector & Highlighter
- Mendeteksi *filler words* Bahasa Indonesia secara real-time pada transkrip (mendukung kata tunggal maupun frasa dua kata, *case-insensitive*, berbasis *word boundary*).
- Daftar default *filler words* Bahasa Indonesia:
  - Frasa: `"apa namanya"`, `"ya kan"`, `"jadi gini"`, `"kayak gitu"`
  - Kata tunggal: `"kayak"`, `"gitu"`, `"sebenernya"`, `"sebenarnya"`, `"maksudnya"`, `"terus"`, `"jadi"`, `"anu"`, `"ehm"`, `"emm"`, `"eee"`, `"kan"`
- Menyorot *filler words* langsung di area transkrip dengan warna kontras, menampilkan **total hitungan**, **persentase terhadap total kata**, serta **Top-3 filler words** yang paling sering diucapkan.
- Pengguna dapat menambah/mengedit daftar *filler words* kustom melalui pengaturan ringan di aplikasi.

### FR-05: Live System Telemetry
- Menampilkan metrik real-time di antarmuka:
  - **Status:** `Siap (Idle)` / `Memuat Model...` / `Mendengarkan (Listening)` / `Memproses...` / `Selesai`
  - **Inference Latency:** waktu komputasi inferensi terakhir (dalam ms / detik) dan rata-rata sesi
  - **End-to-End Update Latency:** jeda dari akhir chunk suara hingga pembaruan transkrip muncul di UI
  - **Real-Time Factor (RTF):** rasio waktu inferensi terhadap durasi segmen audio yang diproses ($\text{RTF} = \frac{T_{\text{infer}}}{T_{\text{audio}}}$)
  - **Durasi Sesi:** timer `MM:SS`

### FR-06: Mode Latihan & Ringkasan Pasca-Sesi
- Menyediakan pilihan mode latihan ringan:
  - **Presentasi Bebas** (timer berjalan maju)
  - **Latihan Wawancara** (menampilkan 1 kartu pertanyaan wawancara acak/pilihan dalam Bahasa Indonesia sebagai panduan bicara, misal *"Ceritakan tentang diri Anda dan latar belakang Anda"*, *"Apa kelebihan dan kekurangan Anda?"*, *"Ceritakan tantangan terbesar dalam proyek terakhir Anda"*)
- Setelah pengguna menekan **Berhenti**, aplikasi menampilkan ringkasan sesi: total kata, durasi bicara efektif, rata-rata WPM + saran singkat, jumlah & rincian *filler words*, serta rata-rata latensi sistem.

### FR-07: Export Transkrip & Session Telemetry Log
- Pengguna dapat mengekspor hasil sesi menjadi:
  - **`.txt`**: Transkrip lengkap + ringkasan metrik WPM dan *filler words*.
  - **`.json`**: Data terstruktur berisi metadata (model, hardware, timestamp), transkrip final, statistik WPM, rincian filler, dan *array* log latensi per inferensi (berguna sebagai bukti empiris untuk Technical Report).

### FR-08: Automated Technical Evaluation Toolkit (`evaluate_asr.py`)
- Menyediakan skrip CLI terpisah yang menggunakan **mesin inferensi ASR lokal yang sama** dengan aplikasi desktop untuk menguji file audio `.wav` (16 kHz) terhadap teks referensi (*ground truth*).
- Menghitung otomatis:
  - **WER** ($\text{WER} = \frac{S + D + I}{N}$), jumlah **Substitutions (S)**, **Deletions (D)**, **Insertions (I)**, dan **CER**;
  - **Average Inference Latency**, **P95 Latency**, dan **RTF**;
  - Ekspor laporan hasil uji (`.csv` / `.md`) beserta contoh kesalahan (*Reference vs Hypothesis*) untuk langsung dipakai pada bagian *Technical Experiment* dan *Error Analysis* di Technical Report.

---

## 6. Kebutuhan Non-Fungsional (*Non-Functional Requirements*)

| ID | Kategori | Persyaratan |
| :--- | :--- | :--- |
| **NFR-01** | **Local-Only Compliance** | Tidak ada panggilan jaringan ke API ASR eksternal saat proses transkripsi. Setelah bobot model terunduh ke cache lokal, aplikasi wajib dapat beroperasi sepenuhnya secara **offline**. |
| **NFR-02** | **Real-Time Responsiveness (CPU)** | Pada CPU laptop modern standar (minimal 4-core x64/ARM64): target *partial update* muncul dalam **≤ 1,0 detik** (model `base`) atau **≤ 1,5 detik** (model `small`), dengan target **RTF < 1,0**. |
| **NFR-03** | **UI Responsiveness** | Proses *audio capture* dan inferensi ASR berjalan pada *background thread* terpisah sehingga GUI `CustomTkinter` tidak pernah membeku (*freeze*) saat merekam atau memuat model. |
| **NFR-04** | **Long-Session Stability** | Latensi inferensi tidak meningkat secara linear saat pengguna berbicara nonstop 3–5 menit berkat pembatasan ukuran *rolling audio buffer* (maksimal 8–10 detik) dan *periodic buffer trimming*. |
| **NFR-05** | **Usability** | Ukuran font transkrip cukup besar dan kontras agar nyaman dibaca sambil berbicara; perbedaan teks **Final** vs **Partial** jelas secara visual; tombol utama (*Mulai / Berhenti*) mudah dijangkau. |
| **NFR-06** | **Maintainability & Explainability** | Kode terpisah secara modular (`audio/`, `asr/`, `analytics/`, `ui/`, `eval/`) sehingga setiap modul mudah diuji, dimodifikasi, dan dijelaskan saat demo evaluasi. |

---

## 7. Arsitektur Sistem & Tech Stack

### 7.1 Diagram Alur Data (Browser AudioWorklet + Local FastAPI/WebSocket)

```text
┌─────────────────────────────────────────────────────────────────────────┐
│               BROWSER CLIENT (HTML/CSS/JS + AudioWorklet)               │
│  [Mic AudioWorklet 16kHz 100ms]  [4 Kartu Metrik]  [Live Transcript]    │
│  [Pengaturan]  [Ringkasan & Export .TXT/.JSON]  [Kuesioner User Test]   │
└───────────────▲───────────────────────────────────────┬─────────────────┘
                │ WebSocket JSON (partial, final, KPI)  │ WebSocket Binary PCM
                │                                       ▼
┌───────────────┴─────────────────────────────────────────────────────────┐
│             LOCAL FASTAPI BACKEND (src/web/server.py — CPU)             │
│  1. Terima chunk Float32 100ms → kuras antrean ke StreamingASRProcessor │
│  2. Energy Gate (RMS) + Silero VAD lokal (ONNX)                         │
│  3. Inferensi lokal (Thread-Locked CPU):                                │
│     • `base-id` (pywhispercpp / maleo-ai whisper-base-id GGML q8_0)     │
│     • `base` & `small` (faster-whisper / CTranslate2 int8)              │
│  4. LocalAgreement-2 + Prefix Alignment + Sliding Window Trim (max 9s)  │
│  5. Hitung WPM, deteksi Filler Words, catat Latency, P95 & RTF          │
└─────────────────────────────────────────────────────────────────────────┘
```

### 7.2 Tech Stack
- **Bahasa Pemrograman:** Python 3.10+ (Backend & Evaluasi), Vanilla HTML5 / CSS3 / JavaScript (Frontend lokal tanpa CDN)
- **Web Server & Real-Time Transport:** `fastapi`, `uvicorn[standard]`, `websockets`
- **Audio Capture & Processing:** Web Audio `AudioWorklet` (browser), `sounddevice`, `numpy`, `scipy` (utilitas & perekaman dataset `.wav`)
- **Local ASR Engines:** `pywhispercpp` (`maleo-ai/whisper-base-id` GGML `q8_0`, default cepat & akurat ID) + `faster-whisper` (CTranslate2 `int8`, pembanding `base` & `small`)
- **VAD (Voice Activity Detection):** RMS Energy Gate + Silero VAD lokal (ONNX Runtime)
- **Evaluation Metrics (LO-2):** `jiwer` (perhitungan WER, CER, S/D/I & alignment)

### 7.3 Struktur Direktori Proyek

```text
D:\Projects\Real-Time-Presentation-Interview-Practice-Coach\
├── PRD.md                          # Dokumen PRD ini
├── README.md                       # Panduan instalasi, penggunaan, tunnel & eksperimen
├── AI_USAGE_LOG.md                 # Log transparansi & verifikasi AI (Section 21)
├── requirements.txt                # Daftar dependency Python
├── main.py                         # Entry point server web lokal LatihBicara (Uvicorn)
├── src/
│   ├── config.py                   # Konstanta audio, model, WPM zones, default fillers
│   ├── audio/
│   │   └── stream.py               # Utilitas RMS, resampling & AudioStreamer (CLI/eval)
│   ├── asr/
│   │   ├── engine.py               # LocalASREngine (WhisperCppEngine & FasterWhisperEngine)
│   │   └── streaming.py            # Rolling buffer, VAD gate, LocalAgreement & trimmer
│   ├── analytics/
│   │   ├── metrics.py              # Kalkulasi live WPM, session stats, RTF & latency
│   │   └── fillers.py              # Detektor & highlighter filler words Bahasa Indonesia
│   ├── utils/
│   │   └── exporter.py             # Export sesi ke .txt dan .json
│   └── web/
│       ├── server.py               # Backend FastAPI + WebSocket /ws/stream + /api/feedback
│       └── static/
│           ├── index.html          # Antarmuka web utama + 3 native <dialog> modals
│           ├── styles.css          # Styling dark studio responsif (100% lokal)
│           ├── app.js              # Klien WebSocket, filler highlighter & validasi form
│           └── pcm-worklet.js      # AudioWorklet downsampler 16 kHz mono Float32 PCM
├── docs/user_testing/              # Protokol uji, kuesioner & CSV hasil partisipan nyata
├── scripts/
│   ├── verify_phase1.py            # Benchmark CPU offline & uji live CLI
│   └── analyze_user_testing.py     # Generator rekap tabel Section 8 (LO-3)
└── eval/
    ├── record_dataset.py           # Perekam interaktif 12 sampel uji nyata (16 kHz WAV)
    ├── evaluate_asr.py             # Skrip evaluasi streaming (WER, CER, S/D/I, Latency, RTF)
    ├── dataset/                    # Folder sampel audio .wav (Baseline, E1, E2, E3)
    └── results/                    # Output evaluasi CSV, JSON & Markdown report
```

---

## 8. Rancangan Antarmuka (*UI Wireframe*)

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  LatihBicara — Real-Time Speaking Coach     [Mic ▼] [Model: small ▼] [⚙]   │
├────────────────────────────────────────────────────────────────────────────┤
│  Mode: (●) Presentasi  ( ) Wawancara    [ ▶ Mulai Latihan ] [ Reset ] [💾]  │
│  Prompt: "Jelaskan tujuan dan arsitektur proyek akhir Anda dalam 2 menit." │
├──────────────────┬──────────────────┬──────────────────┬───────────────────┤
│ KECEPATAN (WPM)  │  FILLER WORDS    │ LATENCY / RTF    │  DURASI & MIC     │
│    134 WPM       │     4 kali       │  0.72 s | 0.41x  │     01:28         │
│   ● IDEAL        │ Top: kayak (2)   │ Status: Listening│ [████████░░░]     │
├──────────────────┴──────────────────┴──────────────────┴───────────────────┤
│  TRANSKRIP REAL-TIME                                                       │
│  ┌──────────────────────────────────────────────────────┬────────────────┐ │
│  │ Selamat pagi semuanya, hari ini saya akan            │ FILLER LIST    │ │
│  │ mempresentasikan proyek akhir kami. [Jadi] masalah   │ • kayak    : 2 │ │
│  │ utama yang sering dialami mahasiswa itu [kayak]      │ • jadi     : 1 │ │
│  │ kesulitan mengatur tempo bicara saat presentasi...   │ • gitu     : 1 │ │
│  │                                                      │                │ │
│  │ ...sehingga kami membangun aplikasi lokal yang       │ TARGET PACE    │ │
│  │ bisa mendeteksi kecepatan bicara secara (langsung)   │ Ideal: 110–150 │ │
│  │  ▲ teks miring/abu = partial transcript              │ WPM            │ │
│  └──────────────────────────────────────────────────────┴────────────────┘ │
│  ● Local Model: faster-whisper (small, int8, CPU) — Offline Mode Ready     │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 9. Rencana Eksperimen Teknis (LO-2)

Eksperimen dilakukan secara sistematis menggunakan skrip `eval/evaluate_asr.py` pada rekaman audio Bahasa Indonesia yang memiliki teks referensi (*ground truth*) terverifikasi.

### 9.1 Kondisi Eksperimen
| Kode | Kondisi | Deskripsi Pengujian | Tujuan Analisis |
| :--- | :--- | :--- | :--- |
| **Baseline** | Bicara Bersih & Normal | Ruangan tenang, jarak mic standar, tempo ideal (~120–140 WPM), Bahasa Indonesia baku/semi-formal. | Mengukur performa dasar WER & latensi sistem. |
| **E1** | Bicara Cepat (*Fast Speech*) | Tempo bicara cepat (>160 WPM, simulasi presentasi terburu-buru/gugup). | Mengukur dampak kecepatan artikulasi terhadap *Deletion* & *Substitution* serta responsivitas streaming. |
| **E2** | *Background Noise* | Ruangan dengan suara kipas/AC atau kebisingan sekitar (simulasi kafe/ruang diskusi kampus). | Mengukur ketahanan VAD dan akurasi model terhadap noise lingkungan. |
| **E3** | *Code-Switching* & Istilah Teknis | Presentasi Bahasa Indonesia yang menyelipkan istilah CS/IT berbahasa Inggris (*"machine learning", "latency", "framework", "database"*). | Mengukur akurasi transkripsi domain mahasiswa CS/IT. |
| **E4** *(Opsional/Nilai Tambah)* | Perbandingan Model `base` vs `small` | Menjalankan dataset yang sama pada model `base` dan `small` (CPU `int8`). | Menganalisis *trade-off* antara akurasi (WER) dan kecepatan (Latency / RTF) pada CPU. |

### 9.2 Metrik Evaluasi
1. **Word Error Rate (WER):**
   $$\text{WER} = \frac{S + D + I}{N}$$
   dengan $S$ = *Substitutions*, $D$ = *Deletions*, $I$ = *Insertions*, dan $N$ = jumlah kata pada teks referensi.
2. **Inference Latency (ms / detik):** rata-rata dan persentil ke-95 (P95) waktu eksekusi inferensi CPU per pembaruan.
3. **Real-Time Factor (RTF):** rasio waktu komputasi terhadap durasi audio ($\text{RTF} < 1{,}0$ menandakan sistem mampu mengejar aliran real-time).

### 9.3 Fokus *Error Analysis*
Mengelompokkan kesalahan aktual dari output sistem ke dalam pola:
- Istilah teknis & *code-switching* Inggris–Indonesia;
- Kata non-baku / percakapan (*"nggak", "gimana", "sebenernya"*);
- *Hesitation fillers* (*"ehm", "uhm", "anu"*) yang secara bawaan cenderung dihapus/dinormalisasi oleh model Whisper (*Deletion* — catatan kritis penting untuk LO-3!);
- Efek bicara cepat dan *background noise*.

---

## 10. Rencana User Testing (LO-3)

### 10.1 Partisipan
- **Jumlah:** Minimal **5 mahasiswa nyata** (target: 5–7 partisipan).
- **Kriteria:** Mahasiswa aktif yang memiliki kebutuhan/pengalaman presentasi kuliah atau wawancara berbahasa Indonesia.

### 10.2 Tugas (*Tasks*) Pengujian
1. **Task 1 — Simulasi Wawancara (1–2 menit):** Pengguna memilih 1 pertanyaan wawancara di aplikasi dan menjawab secara lisan sambil memantau transkrip *live*.
2. **Task 2 — Simulasi Presentasi Singkat (2 menit):** Pengguna mempresentasikan topik bebas/materi kuliah sambil memperhatikan indikator WPM dan *filler words*, lalu meninjau ringkasan akhir sesi.

### 10.3 Pengumpulan & Analisis Feedback
- **Observasi Langsung:** Mencatat kesulitan interaksi, reaksi terhadap jeda/latensi transkrip, dan kesalahan transkripsi yang terlihat selama sesi.
- **Kuesioner Kuantitatif (Skala Likert 1–5):**
  1. *Ease of Use* (Kemudahan penggunaan antarmuka)
  2. *Responsiveness* (Kecepatan muncul dan pembaruan transkrip)
  3. *Transcription Quality* (Ketepatan transkrip Bahasa Indonesia)
  4. *Usefulness for Speaking Practice* (Manfaat fitur WPM & filler words untuk latihan)
  5. *Overall Satisfaction* (Kepuasan keseluruhan)
- **Pertanyaan Terbuka (Wawancara Singkat):**
  - Bagian mana yang paling membantu saat latihan?
  - Kata/kondisi apa yang paling sering salah ditranskrip atau terasa lambat?
  - Fitur apa yang masih kurang atau membingungkan?
- **Sintesis (Bab Discussion):** Setiap temuan *user feedback* wajib dihubungkan silang dengan data *Technical Evaluation* (misal: keluhan user soal istilah Inggris yang salah eja dikonfirmasi oleh tingginya WER pada kondisi E3).

---

## 11. Kepatuhan Penggunaan AI & Integritas Akademik

Sesuai Section 21 spesifikasi Final Project:
1. **Transparansi:** Seluruh bantuan AI (ideasi, penyusunan PRD, penulisan/debugging kode, analisis awal) wajib dicatat pada **AI Usage Log** di Technical Report.
2. **Verifikasi Empiris:** Setiap kode atau parameter yang disarankan AI (misal ukuran chunk, threshold VAD, `compute_type="int8"`, strategi *LocalAgreement*) wajib diuji langsung pada mikrofon & perangkat CPU mahasiswa, lalu dievaluasi dan disesuaikan berdasarkan hasil uji nyata.
3. **Larangan Fabrikasi:** Seluruh hasil eksperimen (WER, latency, RTF) dan data *user testing* (minimal 5 responden) **harus berasal dari pengujian nyata**, bukan hasil generasi AI.
4. **Deklarasi Wajib:** Menyertakan teks *AI Usage Declaration* resmi di akhir Technical Report.

---

## 12. Risiko Teknis & Mitigasi

| Risiko | Dampak | Strategi Mitigasi |
| :--- | :--- | :--- |
| **Latensi model `small` terlalu tinggi di CPU lama** | Transkrip terasa tertinggal (>2 dtk), pengalaman real-time terganggu. | Sediakan opsi pindah model `base` vs `small` langsung di UI; gunakan `int8`, `beam_size=1`, dan batasi jumlah thread CPU optimal (`cpu_threads`). |
| **Latensi makin lambat saat bicara nonstop lama** | Buffer audio terus membesar sehingga waktu inferensi meningkat linear. | Terapkan *sliding window trimming* (maksimal buffer 8–10 dtk) menggunakan *word timestamps* serta *silence commit* saat ada jeda ≥ 0,8 dtk. |
| **Halusinasi Whisper saat hening** (misal muncul teks *"Terima kasih telah menonton"*) | Mengganggu transkrip dan merusak hitungan WPM/WER. | Terapkan RMS Energy Gate sebelum memanggil model + aktifkan `vad_filter=True` + `condition_on_previous_text=False` + filter frasa halusinasi umum. |
| **Model Whisper menghapus *hesitation fillers* (*"ehm/uhm"*)** | Jumlah *hesitation fillers* yang terdeteksi lebih sedikit dari ucapan asli. | Fokuskan detektor pada *lexical fillers* Bahasa Indonesia (*"kayak", "gitu", "apa namanya", "sebenernya", "jadi", "maksudnya"*) yang konsisten ditranskrip, dan dokumentasikan fenomena penghapusan *disfluency* oleh Whisper sebagai temuan kritis di bab Discussion (LO-3). |
| **Ketidakcocokan sample rate mikrofon Windows** | Error saat membuka `sounddevice.InputStream`. | Deteksi perangkat default secara dinamis, gunakan fallback resampling apabila perangkat tidak mendukung 16 kHz secara native. |

---

## 13. Roadmap Implementasi

1. **Fase 1 — Environment & Core Streaming ASR Engine:** Setup Python venv, instalasi `faster-whisper` & `sounddevice`, verifikasi benchmark kecepatan `base` vs `small` di CPU lokal, dan implementasi pipeline streaming (*rolling buffer + VAD + LocalAgreement*).
2. **Fase 2 — Analytics & Desktop UI (`CustomTkinter`):** Implementasi kalkulator live WPM, detektor & highlighter *filler words* Bahasa Indonesia, antarmuka desktop lengkap, mode latihan, ringkasan sesi, serta fitur export `.txt`/`.json`.
3. **Fase 3 — Technical Experimentation (LO-2):** Buat `eval/evaluate_asr.py`, rekam/siapkan sampel audio uji (Baseline, E1, E2, E3, E4), jalankan evaluasi WER/Latency/RTF, dan lakukan *Error Analysis*.
4. **Fase 4 — User Testing (LO-3):** Rekrut ≥5 mahasiswa nyata, jalankan skenario Task 1 & Task 2, kumpulkan observasi dan kuesioner, lalu rangkum hasilnya.
5. **Fase 5 — Technical Report & Persiapan Demo:** Susun laporan 8 bab sesuai template mata kuliah (termasuk diagram arsitektur, screenshot aplikasi, hasil eksperimen, hasil user testing, AI Usage Log & Declaration) dan latihan demo aplikasi.
