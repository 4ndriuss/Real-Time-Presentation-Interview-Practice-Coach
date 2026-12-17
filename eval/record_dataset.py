"""Perekam interaktif dataset audio uji nyata (16 kHz mono WAV) untuk eksperimen LO-2.

Membantu mahasiswa merekam suara asli pada 4 kondisi eksperimen (Baseline, E1–E3)
dan secara otomatis menyusun `eval/manifest.csv` tanpa memerlukan software eksternal.

Penggunaan:
    python eval/record_dataset.py --list
    python eval/record_dataset.py
    python eval/record_dataset.py --resume
    python eval/record_dataset.py --condition E2_BackgroundNoise
    python eval/record_dataset.py --sample e3_codeswitch_01
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import queue
import sys
import threading

import numpy as np
from scipy.io import wavfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.stream import AudioStreamer, compute_rms, list_input_devices
from src.config import EVAL_DIR, SAMPLE_RATE


@dataclass(frozen=True)
class RecordingPrompt:
    sample_id: str
    condition: str
    instruction: str
    reference: str


DEFAULT_RECORDING_PROMPTS: tuple[RecordingPrompt, ...] = (
    # --- Baseline: Ruangan tenang, tempo ideal ~120–140 WPM ---
    RecordingPrompt(
        sample_id="baseline_01",
        condition="Baseline",
        instruction="Ruangan tenang, jarak mic normal, bicara jelas dengan tempo santai/ideal.",
        reference=(
            "Selamat pagi semuanya, hari ini saya akan mempresentasikan proyek akhir saya "
            "mengenai aplikasi latihan berbicara secara langsung."
        ),
    ),
    RecordingPrompt(
        sample_id="baseline_02",
        condition="Baseline",
        instruction="Ruangan tenang, tempo ideal (simulasi pembukaan wawancara magang).",
        reference=(
            "Perkenalkan nama saya mahasiswa ilmu komputer yang sedang mempersiapkan diri "
            "untuk wawancara magang di bidang pengembangan perangkat lunak."
        ),
    ),
    RecordingPrompt(
        sample_id="baseline_03",
        condition="Baseline",
        instruction="Ruangan tenang, tempo ideal, artikulasi jelas.",
        reference=(
            "Tujuan utama sistem ini adalah membantu pembicara memantau kecepatan bicara "
            "dan mengurangi kata pengisi selama presentasi berlangsung."
        ),
    ),
    # --- E1: Fast Speech (>160 WPM) ---
    RecordingPrompt(
        sample_id="e1_fast_01",
        condition="E1_FastSpeech",
        instruction="Bicara CEPAT (>160 WPM), seperti sedang gugup atau dikejar waktu presentasi.",
        reference=(
            "Karena waktu presentasi sangat terbatas saya akan langsung menjelaskan alur kerja "
            "sistem mulai dari pengambilan suara hingga transkripsi teks."
        ),
    ),
    RecordingPrompt(
        sample_id="e1_fast_02",
        condition="E1_FastSpeech",
        instruction="Bicara CEPAT (>160 WPM), tanpa jeda panjang antar kata.",
        reference=(
            "Pada proyek terakhir kemarin saya bertanggung jawab merancang antarmuka pengguna "
            "sekaligus memperbaiki kendala performa sebelum tenggat waktu berakhir."
        ),
    ),
    RecordingPrompt(
        sample_id="e1_fast_03",
        condition="E1_FastSpeech",
        instruction="Bicara CEPAT (>160 WPM) dalam satu tarikan kalimat mengalir.",
        reference=(
            "Ketika pembicara merasa gugup biasanya tempo berbicara menjadi terlalu cepat "
            "sehingga audiens kesulitan menangkap poin penting yang disampaikan."
        ),
    ),
    # --- E2: Background Noise ---
    RecordingPrompt(
        sample_id="e2_noise_01",
        condition="E2_BackgroundNoise",
        instruction="Nyalakan kipas/AC atau putar suara ambient kafe/ruang diskusi di dekat mic.",
        reference=(
            "Meskipun berada di ruangan yang cukup bising aplikasi pengenalan suara lokal ini "
            "diharapkan tetap mampu menangkap kalimat dengan jelas."
        ),
    ),
    RecordingPrompt(
        sample_id="e2_noise_02",
        condition="E2_BackgroundNoise",
        instruction="Tetap dengan background noise (kipas/ambient), bicara dengan tempo normal.",
        reference=(
            "Pengujian kebisingan latar belakang sangat penting dilakukan untuk mengetahui "
            "seberapa tangguh deteksi aktivitas suara terhadap gangguan sekitar."
        ),
    ),
    RecordingPrompt(
        sample_id="e2_noise_03",
        condition="E2_BackgroundNoise",
        instruction="Tetap dengan background noise, bicara dengan volume wajar.",
        reference=(
            "Saat berlatih di ruang diskusi kampus suara kipas angin atau percakapan orang lain "
            "sering kali memengaruhi ketepatan hasil transkripsi."
        ),
    ),
    # --- E3: Code-Switching Istilah Teknis CS/IT + Lexical Fillers ---
    RecordingPrompt(
        sample_id="e3_codeswitch_01",
        condition="E3_CodeSwitching",
        instruction="Ruangan tenang, ucapkan campuran Bahasa Indonesia & istilah Inggris secara alami.",
        reference=(
            "Sistem ini memakai arsitektur transformer dan quantization lokal supaya latency "
            "tetap rendah tanpa memakai external API."
        ),
    ),
    RecordingPrompt(
        sample_id="e3_codeswitch_02",
        condition="E3_CodeSwitching",
        instruction="Ucapkan secara santai (mencakup filler 'jadi', 'sebenernya', 'kayak' & istilah IT).",
        reference=(
            "Jadi sebenernya tantangan terbesar saat membangun backend aplikasi itu kayak "
            "menjaga koneksi database dan framework tetap stabil."
        ),
    ),
    RecordingPrompt(
        sample_id="e3_codeswitch_03",
        condition="E3_CodeSwitching",
        instruction="Ucapkan istilah teknis CS/IT dengan pelafalan alami mahasiswa Indonesia.",
        reference=(
            "Untuk mengukur akurasi machine learning kita menghitung word error rate dan "
            "real time factor secara otomatis menggunakan python."
        ),
    ),
)


def save_wav_16k_int16(samples: np.ndarray, path: Path) -> None:
    """Menyimpan sinyal float32 [-1, 1] ke file WAV 16 kHz mono 16-bit PCM."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    wavfile.write(str(path), SAMPLE_RATE, pcm16)


def record_until_enter(device_index: int | None = None) -> np.ndarray:
    """Merekam audio 16 kHz mono melalui AudioStreamer hingga pengguna menekan Enter."""
    chunks: list[np.ndarray] = []
    stop_event = threading.Event()

    def _wait_enter() -> None:
        input()
        stop_event.set()

    with AudioStreamer(device_index=device_index) as streamer:
        print("  ● MEREKAM... (tekan [Enter] untuk berhenti)")
        waiter = threading.Thread(target=_wait_enter, daemon=True)
        waiter.start()

        while not stop_event.is_set():
            try:
                chunk = streamer.audio_queue.get(timeout=0.1)
                chunks.append(chunk.samples)
            except queue.Empty:
                continue

        # Kuras sisa chunk terakhir
        while True:
            try:
                chunk = streamer.audio_queue.get_nowait()
                chunks.append(chunk.samples)
            except queue.Empty:
                break

    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32)


def write_manifest(
    prompts: tuple[RecordingPrompt, ...],
    dataset_dir: Path,
    manifest_path: Path,
) -> int:
    """Menulis `eval/manifest.csv` berisi seluruh sampel yang file `.wav`-nya sudah tersedia."""
    rows: list[dict[str, str]] = []
    for p in prompts:
        wav_path = dataset_dir / f"{p.sample_id}.wav"
        if wav_path.exists():
            rel_path = wav_path.relative_to(PROJECT_ROOT).as_posix()
            rows.append(
                {
                    "sample_id": p.sample_id,
                    "audio_path": rel_path,
                    "condition": p.condition,
                    "reference": p.reference,
                }
            )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["sample_id", "audio_path", "condition", "reference"]
        )
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Perekam Dataset Uji Nyata LatihBicara (LO-2)")
    parser.add_argument("--list", action="store_true", help="Tampilkan daftar 12 naskah tanpa merekam")
    parser.add_argument("--resume", action="store_true", help="Lewati sampel yang file .wav-nya sudah ada")
    parser.add_argument("--condition", type=str, default=None, help="Filter kondisi tertentu (mis. Baseline)")
    parser.add_argument("--sample", type=str, default=None, help="Rekam ulang 1 sample_id tertentu")
    parser.add_argument("--device", type=int, default=None, help="Indeks perangkat mikrofon input")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=EVAL_DIR / "manifest.csv",
        help="Path output manifest CSV (default: eval/manifest.csv)",
    )
    args = parser.parse_args()

    dataset_dir = EVAL_DIR / "dataset"

    if args.list:
        print("=== Daftar 12 Naskah Pengujian Eksperimen LO-2 ===")
        for i, p in enumerate(DEFAULT_RECORDING_PROMPTS, start=1):
            exists = "[OK]" if (dataset_dir / f"{p.sample_id}.wav").exists() else "[  ]"
            print(f"{i:02d}. {exists} {p.sample_id:<18} ({p.condition})")
            print(f"       Arahan : {p.instruction}")
            print(f"       Teks   : {p.reference}\n")
        return

    devices = list_input_devices()
    print("=== Perekam Dataset Uji LatihBicara (16 kHz Mono WAV) ===")
    if args.device is not None:
        print(f"Menggunakan mikrofon indeks [{args.device}]")
    else:
        default_dev = next((d for d in devices if d.is_default), None)
        print(f"Mikrofon aktif: {default_dev.label if default_dev else 'Default Sistem'}")

    selected = list(DEFAULT_RECORDING_PROMPTS)
    if args.condition:
        selected = [p for p in selected if p.condition.lower() == args.condition.lower()]
    if args.sample:
        selected = [p for p in selected if p.sample_id.lower() == args.sample.lower()]
    if not selected:
        print("Tidak ada naskah yang cocok dengan filter tersebut.")
        return

    print(f"Jumlah sampel dalam sesi ini: {len(selected)}\n")

    for idx, prompt in enumerate(selected, start=1):
        wav_path = dataset_dir / f"{prompt.sample_id}.wav"
        if args.resume and wav_path.exists():
            print(f"[{idx:02d}/{len(selected):02d}] Lewati {prompt.sample_id} (sudah ada).")
            continue

        print("=" * 74)
        print(f"[{idx:02d}/{len(selected):02d}] {prompt.sample_id}  |  Kondisi: {prompt.condition}")
        print(f"Arahan : {prompt.instruction}")
        print(f"Bacakan:\n  \"{prompt.reference}\"")
        print("-" * 74)

        while True:
            cmd = input("Tekan [Enter] untuk mulai merekam, 'l' untuk lewati, atau 'q' untuk keluar: ").strip().lower()
            if cmd == "q":
                total_saved = write_manifest(DEFAULT_RECORDING_PROMPTS, dataset_dir, args.manifest)
                print(f"\nKeluar. Manifest diperbarui ({total_saved} sampel tersimpan di {args.manifest}).")
                return
            if cmd == "l":
                print("  -> Dilewati.\n")
                break

            audio = record_until_enter(device_index=args.device)
            dur = len(audio) / float(SAMPLE_RATE)
            rms = compute_rms(audio)
            peak = float(np.max(np.abs(audio))) if audio.size else 0.0
            print(f"  Selesai: durasi={dur:.2f} dtk | avg RMS={rms:.4f} | peak={peak:.3f}")
            if dur < 1.0:
                print("  PERINGATAN: Rekaman terlalu pendek (<1 dtk). Disarankan ulangi.")
            elif peak < 0.03:
                print("  PERINGATAN: Volume suara sangat pelan. Coba lebih dekat ke mikrofon.")

            choice = input("  Pilih aksi — [s] Simpan (default) / [u] Ulangi / [l] Lewati: ").strip().lower()
            if choice == "u":
                continue
            if choice == "l":
                print("  -> Tidak disimpan.\n")
                break

            save_wav_16k_int16(audio, wav_path)
            total_saved = write_manifest(DEFAULT_RECORDING_PROMPTS, dataset_dir, args.manifest)
            print(f"  Tersimpan ke {wav_path} (manifest: {total_saved} sampel).\n")
            break

    total_saved = write_manifest(DEFAULT_RECORDING_PROMPTS, dataset_dir, args.manifest)
    print("=" * 74)
    print(f"Selesai! Total {total_saved} sampel tercatat di {args.manifest}.")
    print("Langkah selanjutnya — jalankan evaluasi teknis 100% offline:")
    print("  .venv\\Scripts\\python.exe eval\\evaluate_asr.py --manifest eval\\manifest.csv --models base-id base small --offline")


if __name__ == "__main__":
    main()
