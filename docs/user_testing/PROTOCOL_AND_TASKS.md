# Panduan Protokol & Lembar Observasi User Testing — LatihBicara (LO-3)

Dokumen ini disusun sesuai **Section 5–9 & 21.7** spesifikasi Final Project COMP6822001 (*Speech Recognition*). Pengujian wajib dilakukan terhadap **minimal 5 target user nyata** (*undergraduate students*), bukan simulasi atau data buatan AI.

---

## 1. Kriteria Target Pengguna (Section 5 & 6)

- **Jumlah minimum:** **5 partisipan nyata** (`U1` – `U5`, disarankan 5–7 orang).
- **Profil target user:** Mahasiswa sarjana (S1) aktif — khususnya jurusan Computer Science / IT atau mahasiswa lain yang secara nyata memiliki kebutuhan latihan presentasi kuliah, demo proyek, seminar/sidang, atau wawancara magang/kerja berbahasa Indonesia.
- **Durasi per partisipan:** ± 6–8 menit (1 menit briefing, 4 menit menjalankan Task 1–2 di aplikasi, 2 menit mengisi kuesioner & wawancara singkat).

---

## 2. Persiapan Sebelum Pengujian (*Pre-Test Checklist*)

- [ ] Jalankan server web lokal LatihBicara di laptop kamu: `.venv\Scripts\python.exe main.py --no-browser`.
- [ ] Pastikan model default **`base-id`** sudah termuat (`● base-id · 100% Lokal`).
- [ ] **Jika menguji secara tatap muka / lokal:** Buka `http://127.0.0.1:8000` di browser laptop (boleh matikan Wi-Fi untuk menunjukkan 100% offline).
- [ ] **Jika menguji secara online / jarak jauh:** Jalankan tunnel HTTPS sementara di terminal kedua (`cloudflared tunnel --url http://127.0.0.1:8000`) lalu kirimkan link `https://xxxx.trycloudflare.com` ke partisipan **satu per satu** agar CPU tetap responsif. *(Inferensi ASR tetap berjalan 100% lokal di CPU laptop kamu tanpa External API.)*
- [ ] Pastikan partisipan mengizinkan akses mikrofon browser saat menekan **Mulai Latihan**.
- [ ] **Opsional (untuk bukti laporan Section 16):** Ambil 2–3 *screenshot* tampilan browser saat transkrip *live* berjalan dan modal **Ringkasan Sesi**.

---

## 3. Naskah Briefing & Tugas Pengujian (Section 7.1)

Bacakan singkat ke partisipan sebelum mulai:
> *"Aplikasi ini bernama **LatihBicara**, sebuah alat bantu latihan presentasi dan wawancara berbahasa Indonesia berbasis pengenalan suara lokal real-time. Kamu tidak sedang dinilai kemampuan bicaranya — yang sedang kita uji adalah aplikasinya. Coba gunakan aplikasi secara alami dan beri tahu secara jujur bagian mana yang membantu, membingungkan, terasa lambat, atau salah menangkap kata."*

### **Task 1 — Simulasi Wawancara (1–2 menit)**
1. Minta partisipan memilih mode **`Wawancara`** pada antarmuka aplikasi.
2. Minta partisipan membaca prompt yang muncul (boleh klik **`Ganti Prompt`** jika ingin pertanyaan lain, misal *"Ceritakan tentang diri Anda"* atau *"Jelaskan proyek tersulit yang pernah Anda kerjakan"*).
3. Minta partisipan mengklik **`▶ Mulai Latihan`** dan menjawab pertanyaan secara lisan selama **1–2 menit** sambil sesekali melihat transkrip *real-time*.
4. Minta partisipan mengklik **`■ Berhenti`**, lalu meninjau sekilas **Ringkasan Sesi**.

### **Task 2 — Simulasi Presentasi Singkat & Fitur Coaching (2 menit)**
1. Minta partisipan klik **`Reset`**, lalu berpindah ke mode **`Presentasi`**.
2. Minta partisipan mempresentasikan topik bebas atau salah satu proyek kuliahnya (boleh menyelipkan istilah teknis IT/Inggris secara alami) selama **± 2 menit** sambil memperhatikan:
   - indikator kecepatan bicara (**WPM** & warna zona Lambat / Ideal / Cepat), serta
   - deteksi & sorotan ***filler words*** (kata kuning seperti *"jadi", "kayak", "gitu", "sebenernya"*).
3. Minta partisipan klik **`■ Berhenti`**, membaca **Saran Latihan** pada modal Ringkasan Sesi, mencoba unduh **`.TXT`/`.JSON`** (opsional), lalu mengklik **`Isi Kuesioner Uji`** (atau tombol **`Kuesioner Uji`** di kanan atas layar) untuk mengirimkan penilaian skala 1–5 dan komentar asli secara langsung.

---

## 4. Lembar Observasi Peneliti (Section 7.2)

Catat pengamatan objektif selama setiap partisipan (`U1`–`U5`) menjalankan Task 1 & Task 2:

| Kode User | Profil Singkat (Jurusan / Smt) | Kesulitan Navigasi / Interaksi | Reaksi terhadap Latensi / Responsivitas | Contoh Kata Salah Transkrip (ID / Istilah Inggris) | Respons terhadap Indikator WPM & Filler | Catatan Tambahan |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **U1** | *(isi nyata)* | | | | | |
| **U2** | *(isi nyata)* | | | | | |
| **U3** | *(isi nyata)* | | | | | |
| **U4** | *(isi nyata)* | | | | | |
| **U5** | *(isi nyata)* | | | | | |

---

## 5. Checklist Analisis Feedback (Section 7.4 & Section 9)

Setiap pengisian melalui tombol **Kuesioner Uji** di aplikasi web otomatis tersimpan ke `docs/user_testing/user_testing_results.csv` sekaligus memperbarui `docs/user_testing/user_testing_summary.md`. Jika ada pengisian manual atau ingin menyegarkan rekap ulang, jalankan:

```powershell
.venv\Scripts\python.exe scripts\analyze_user_testing.py
```

Pastikan pada **Bab 7 (Discussion)** kamu menghubungkan langsung temuan *user testing* dengan hasil eksperimen teknis LO-2 (`eval/results/eval_streaming_20261214_133205/evaluation_report.md`):
- *Contoh koneksi silang:* Jika partisipan melaporkan istilah bahasa Inggris / teknis IT sering salah eja (mis. `python`, `backend`, `latency`), hubungkan langsung dengan tingginya WER `base-id` pada kondisi **E3_CodeSwitching (27,45%)** dibanding **Baseline (9,62%)**!
- *Contoh koneksi silang:* Jika partisipan merasa transkrip cukup responsif, konfirmasikan dengan data empiris **Avg Latency `0,71 s`**, **P95 `0,79 s`**, dan **RTF `0,29x`** pada model `base-id`.
