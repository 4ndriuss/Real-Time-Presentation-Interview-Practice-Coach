"""Toolkit Evaluasi Teknis Real-Time ASR untuk LO-2 (FR-08, Section 12–14 COMP6822001).

Menjalankan simulasi streaming deterministik (potongan 100 ms melewati `StreamingASRProcessor`
yang sama persis dengan aplikasi desktop) untuk menghitung:
- WER = (S + D + I) / N (micro-averaged per kondisi & keseluruhan), CER, Hits/S/D/I/N
- Average & P95 Inference Latency, Real-Time Factor (RTF), Time-to-First-Partial (TTFP)
- Perbandingan antar model lokal (mis. `base-id` vs `base` vs `small` — kondisi E4)
- Ekstraksi contoh kesalahan tingkat kata (Substitution / Deletion / Insertion) sesuai Section 14

Penggunaan:
    python eval/evaluate_asr.py --manifest eval/manifest.csv --models base-id base small --offline
    python eval/evaluate_asr.py --manifest eval/manifest.csv --models base-id --mode streaming
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import re
import sys
import time
from typing import Callable

import jiwer
import numpy as np
from scipy.io import wavfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics.metrics import percentile
from src.asr.engine import LocalASREngine
from src.asr.streaming import ASREngineProtocol, StreamingASRProcessor
from src.audio.stream import AudioChunk, compute_rms, resample_to_target
from src.config import (
    ASR_CPU_THREADS,
    AVAILABLE_MODELS,
    CHUNK_SAMPLES,
    DEFAULT_MODEL_SIZE,
    EVAL_DIR,
    RMS_SPEECH_THRESHOLD,
    SAMPLE_RATE,
)

_NORM_PUNCT_RE = re.compile(r"[^\w\s]+", flags=re.UNICODE)


@dataclass(frozen=True)
class ManifestItem:
    """Satu sampel audio uji beserta kondisi eksperimen dan transkrip ground truth."""

    sample_id: str
    audio_path: Path
    condition: str
    reference: str


@dataclass(frozen=True)
class WordErrorItem:
    """Satu kesalahan tingkat kata untuk tabel Error Analysis (Section 14)."""

    sample_id: str
    condition: str
    model_size: str
    reference_span: str
    hypothesis_span: str
    error_type: str  # "Substitution" | "Deletion" | "Insertion"


@dataclass(frozen=True)
class UtteranceEvalResult:
    """Hasil evaluasi satu file audio pada satu model."""

    sample_id: str
    condition: str
    model_size: str
    backend_name: str
    eval_mode: str
    audio_duration_sec: float
    reference_raw: str
    hypothesis_raw: str
    reference_norm: str
    hypothesis_norm: str
    wer: float
    cer: float
    ref_words: int
    hits: int
    substitutions: int
    deletions: int
    insertions: int
    avg_infer_latency_sec: float
    p95_infer_latency_sec: float
    max_infer_latency_sec: float
    avg_rtf: float
    ttfp_sec: float
    infer_cycles: int


def normalize_eval_text(text: str) -> str:
    """Normalisasi standar evaluasi ASR: huruf kecil, hapus tanda baca, rapikan spasi."""
    cleaned = _NORM_PUNCT_RE.sub(" ", text.lower())
    return " ".join(cleaned.split()).strip()


def load_wav_16k_mono(wav_path: Path) -> np.ndarray:
    """Memuat file `.wav` menjadi array 1D `float32` 16 kHz mono dalam rentang [-1, 1]."""
    sr, data = wavfile.read(str(wav_path))
    arr = np.asarray(data)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)

    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        # Handle unsigned 8-bit PCM (0..255) maupun signed 16/32-bit PCM
        if info.min == 0:
            mid = (info.max + 1) / 2.0
            samples = (arr.astype(np.float32) - mid) / mid
        else:
            samples = arr.astype(np.float32) / float(max(abs(info.min), abs(info.max)))
    else:
        samples = arr.astype(np.float32)

    if sr != SAMPLE_RATE:
        samples = resample_to_target(samples, source_rate=int(sr), target_rate=SAMPLE_RATE)

    return np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)


def compute_text_metrics(
    reference_raw: str,
    hypothesis_raw: str,
) -> tuple[str, str, float, float, int, int, int, int, int, list[tuple[str, str, str]]]:
    """Menghitung WER, CER, H/S/D/I/N, serta daftar error tingkat kata memakai `jiwer`."""
    ref_norm = normalize_eval_text(reference_raw)
    hyp_norm = normalize_eval_text(hypothesis_raw)

    ref_tokens = ref_norm.split()
    n_ref = len(ref_tokens)
    if n_ref == 0:
        return ref_norm, hyp_norm, 0.0, 0.0, 0, 0, 0, 0, 0, []

    if not hyp_norm:
        errors = [(tok, "∅", "Deletion") for tok in ref_tokens]
        return ref_norm, hyp_norm, 1.0, 1.0, n_ref, 0, 0, n_ref, 0, errors

    word_out = jiwer.process_words(ref_norm, hyp_norm)
    cer_val = float(jiwer.cer(ref_norm, hyp_norm))

    ref_list = word_out.references[0]
    hyp_list = word_out.hypotheses[0]
    extracted_errors: list[tuple[str, str, str]] = []

    for chunk in word_out.alignments[0]:
        if chunk.type == "equal":
            continue
        ref_span = " ".join(ref_list[chunk.ref_start_idx : chunk.ref_end_idx]) or "∅"
        hyp_span = " ".join(hyp_list[chunk.hyp_start_idx : chunk.hyp_end_idx]) or "∅"
        if chunk.type == "substitute":
            extracted_errors.append((ref_span, hyp_span, "Substitution"))
        elif chunk.type == "delete":
            extracted_errors.append((ref_span, "∅", "Deletion"))
        elif chunk.type == "insert":
            extracted_errors.append(("∅", hyp_span, "Insertion"))

    return (
        ref_norm,
        hyp_norm,
        float(word_out.wer),
        cer_val,
        n_ref,
        int(word_out.hits),
        int(word_out.substitutions),
        int(word_out.deletions),
        int(word_out.insertions),
        extracted_errors,
    )


def load_manifest(manifest_path: Path) -> list[ManifestItem]:
    """Membaca file CSV manifest (`audio_path,condition,reference`, opsional `sample_id`)."""
    items: list[ManifestItem] = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            raw_path = (row.get("audio_path") or "").strip()
            condition = (row.get("condition") or "Baseline").strip()
            reference = (row.get("reference") or "").strip()
            if not raw_path:
                continue

            audio_path = Path(raw_path)
            if not audio_path.is_absolute():
                # Coba relatif terhadap root proyek, lalu relatif terhadap folder manifest
                cand_root = PROJECT_ROOT / audio_path
                audio_path = cand_root if cand_root.exists() else (manifest_path.parent / audio_path)

            sample_id = (row.get("sample_id") or audio_path.stem or f"sample_{idx:02d}").strip()
            items.append(
                ManifestItem(
                    sample_id=sample_id,
                    audio_path=audio_path,
                    condition=condition,
                    reference=reference,
                )
            )
    return items


def evaluate_utterance(
    item: ManifestItem,
    engine: ASREngineProtocol,
    *,
    model_size: str,
    backend_name: str,
    eval_mode: str = "streaming",
    rms_threshold: float = RMS_SPEECH_THRESHOLD,
) -> tuple[UtteranceEvalResult, list[WordErrorItem]]:
    """Mengevaluasi satu file `.wav` pada mode `streaming` (default) atau `batch`."""
    samples = load_wav_16k_mono(item.audio_path)
    audio_dur = len(samples) / float(SAMPLE_RATE)

    infer_latencies: list[float] = []
    rtfs: list[float] = []
    ttfp_sec = 0.0
    hypothesis_raw = ""

    if eval_mode == "batch":
        res = engine.transcribe(samples, vad_filter=True, word_timestamps=True)
        hypothesis_raw = res.text
        if res.inference_time_sec > 0:
            infer_latencies.append(res.inference_time_sec)
            rtfs.append(res.rtf)
        ttfp_sec = res.inference_time_sec
    else:
        processor = StreamingASRProcessor(
            engine=engine,
            rms_threshold=rms_threshold,
            use_silero_vad=True,
        )
        first_speech_audio_sec: float | None = None
        first_partial_recorded = False
        final_text = ""

        # Alirkan audio per 100 ms seperti mikrofon real-time
        for offset in range(0, len(samples), CHUNK_SAMPLES):
            chunk_samples = samples[offset : offset + CHUNK_SAMPLES]
            if chunk_samples.size == 0:
                continue
            chunk_dur = chunk_samples.size / float(SAMPLE_RATE)
            rms = compute_rms(chunk_samples)
            if first_speech_audio_sec is None and rms >= rms_threshold:
                first_speech_audio_sec = offset / float(SAMPLE_RATE)

            chunk = AudioChunk(
                samples=chunk_samples,
                rms=rms,
                wall_time=time.perf_counter(),
                duration_sec=chunk_dur,
            )
            upd = processor.process_chunk(chunk)
            if upd is not None:
                final_text = upd.full_text
                if upd.inference_latency_sec > 0.0:
                    infer_latencies.append(upd.inference_latency_sec)
                    rtfs.append(upd.rtf)
                if not first_partial_recorded and upd.full_text.strip():
                    onset = first_speech_audio_sec if first_speech_audio_sec is not None else 0.0
                    ttfp_sec = max(
                        upd.inference_latency_sec,
                        (upd.session_audio_sec - onset) + upd.inference_latency_sec,
                    )
                    first_partial_recorded = True

        flushed = processor.flush()
        if flushed is not None:
            final_text = flushed.final_text or flushed.full_text
            if flushed.inference_latency_sec > 0.0:
                infer_latencies.append(flushed.inference_latency_sec)
                rtfs.append(flushed.rtf)
            if not first_partial_recorded and final_text.strip():
                onset = first_speech_audio_sec if first_speech_audio_sec is not None else 0.0
                ttfp_sec = max(
                    flushed.inference_latency_sec,
                    (flushed.session_audio_sec - onset) + flushed.inference_latency_sec,
                )

        hypothesis_raw = final_text.strip()

    (
        ref_norm,
        hyp_norm,
        wer_val,
        cer_val,
        n_ref,
        hits,
        subs,
        dels,
        ins,
        raw_errors,
    ) = compute_text_metrics(item.reference, hypothesis_raw)

    avg_infer = sum(infer_latencies) / len(infer_latencies) if infer_latencies else 0.0
    p95_infer = percentile(infer_latencies, 95.0)
    max_infer = max(infer_latencies) if infer_latencies else 0.0
    avg_rtf = sum(rtfs) / len(rtfs) if rtfs else 0.0

    result = UtteranceEvalResult(
        sample_id=item.sample_id,
        condition=item.condition,
        model_size=model_size,
        backend_name=backend_name,
        eval_mode=eval_mode,
        audio_duration_sec=round(audio_dur, 3),
        reference_raw=item.reference,
        hypothesis_raw=hypothesis_raw,
        reference_norm=ref_norm,
        hypothesis_norm=hyp_norm,
        wer=round(wer_val, 4),
        cer=round(cer_val, 4),
        ref_words=n_ref,
        hits=hits,
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        avg_infer_latency_sec=round(avg_infer, 4),
        p95_infer_latency_sec=round(p95_infer, 4),
        max_infer_latency_sec=round(max_infer, 4),
        avg_rtf=round(avg_rtf, 4),
        ttfp_sec=round(ttfp_sec, 4),
        infer_cycles=len(infer_latencies),
    )

    error_items = [
        WordErrorItem(
            sample_id=item.sample_id,
            condition=item.condition,
            model_size=model_size,
            reference_span=ref_s,
            hypothesis_span=hyp_s,
            error_type=err_t,
        )
        for ref_s, hyp_s, err_t in raw_errors
    ]
    return result, error_items


def _aggregate_group(rows: list[UtteranceEvalResult]) -> dict[str, object]:
    """Agregasi metrik micro-averaged (WER = sum(S+D+I)/sum(N)) untuk 1 grup."""
    total_n = sum(r.ref_words for r in rows)
    total_s = sum(r.substitutions for r in rows)
    total_d = sum(r.deletions for r in rows)
    total_i = sum(r.insertions for r in rows)
    total_h = sum(r.hits for r in rows)
    wer = ((total_s + total_d + total_i) / total_n) if total_n > 0 else 0.0

    # Micro CER berdasarkan panjang teks referensi ter-normalisasi
    cer_num = sum(r.cer * max(1, len(r.reference_norm)) for r in rows)
    cer_den = sum(max(1, len(r.reference_norm)) for r in rows)
    cer = (cer_num / cer_den) if cer_den > 0 else 0.0

    infer_list = [r.avg_infer_latency_sec for r in rows if r.infer_cycles > 0]
    p95_list = [r.p95_infer_latency_sec for r in rows if r.infer_cycles > 0]
    rtf_list = [r.avg_rtf for r in rows if r.infer_cycles > 0]
    ttfp_list = [r.ttfp_sec for r in rows if r.ttfp_sec > 0]

    return {
        "samples": len(rows),
        "total_audio_sec": round(sum(r.audio_duration_sec for r in rows), 2),
        "ref_words": total_n,
        "hits": total_h,
        "substitutions": total_s,
        "deletions": total_d,
        "insertions": total_i,
        "wer": round(wer, 4),
        "wer_pct": round(wer * 100.0, 2),
        "cer": round(cer, 4),
        "cer_pct": round(cer * 100.0, 2),
        "avg_infer_latency_sec": round(sum(infer_list) / len(infer_list), 4) if infer_list else 0.0,
        "p95_infer_latency_sec": round(max(p95_list), 4) if p95_list else 0.0,
        "avg_rtf": round(sum(rtf_list) / len(rtf_list), 4) if rtf_list else 0.0,
        "avg_ttfp_sec": round(sum(ttfp_list) / len(ttfp_list), 4) if ttfp_list else 0.0,
    }


def write_evaluation_outputs(
    results: list[UtteranceEvalResult],
    errors: list[WordErrorItem],
    *,
    output_dir: Path,
    manifest_path: Path,
    eval_mode: str,
) -> tuple[Path, Path, Path]:
    """Menulis `detailed_results.csv`, `summary_results.json`, dan `evaluation_report.md`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "detailed_results.csv"
    json_path = output_dir / "summary_results.json"
    md_path = output_dir / "evaluation_report.md"

    # 1. CSV rinci per sampel x model
    fieldnames = list(UtteranceEvalResult.__dataclass_fields__.keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(asdict(row))

    # Agregasi per model & per (model, condition)
    by_model: dict[str, list[UtteranceEvalResult]] = defaultdict(list)
    by_model_cond: dict[str, dict[str, list[UtteranceEvalResult]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in results:
        by_model[r.model_size].append(r)
        by_model_cond[r.model_size][r.condition].append(r)

    summary_by_model = {m: _aggregate_group(rows) for m, rows in by_model.items()}
    summary_by_condition = {
        m: {cond: _aggregate_group(c_rows) for cond, c_rows in cond_map.items()}
        for m, cond_map in by_model_cond.items()
    }

    # 2. JSON terstruktur
    summary_payload = {
        "metadata": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "manifest": str(manifest_path),
            "eval_mode": eval_mode,
            "cpu_threads": ASR_CPU_THREADS,
            "hardware": {
                "os": f"{platform.system()} {platform.release()}",
                "processor": platform.processor(),
                "logical_cpus": os.cpu_count(),
            },
        },
        "overall_by_model": summary_by_model,
        "by_model_and_condition": summary_by_condition,
        "utterances": [asdict(r) for r in results],
        "word_errors": [asdict(e) for e in errors],
    }
    json_path.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 3. Laporan Markdown siap kutip ke Technical Report (Bab 5 & Section 14)
    md_lines = [
        "# Laporan Evaluasi Teknis ASR — LatihBicara (LO-2)",
        "",
        f"- **Tanggal Evaluasi:** {summary_payload['metadata']['generated_at']}",
        f"- **Manifest Dataset:** `{manifest_path.name}`",
        f"- **Mode Evaluasi:** `{eval_mode}` (100% Local CPU, `{ASR_CPU_THREADS}` threads)",
        f"- **Perangkat:** {platform.system()} {platform.release()} ({os.cpu_count()} logical CPUs)",
        "",
        "---",
        "",
        "## 1. Perbandingan Keseluruhan Antar Model (E4: Trade-off Akurasi vs Latensi)",
        "",
        "| Model | Sampel | N Kata | S | D | I | WER (%) | CER (%) | Avg Latency (s) | P95 Latency (s) | Avg TTFP (s) | Avg RTF |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for model_name, agg in summary_by_model.items():
        md_lines.append(
            f"| `{model_name}` | {agg['samples']} | {agg['ref_words']} | "
            f"{agg['substitutions']} | {agg['deletions']} | {agg['insertions']} | "
            f"**{agg['wer_pct']:.2f}%** | {agg['cer_pct']:.2f}% | "
            f"{agg['avg_infer_latency_sec']:.3f} | {agg['p95_infer_latency_sec']:.3f} | "
            f"{agg['avg_ttfp_sec']:.2f} | {agg['avg_rtf']:.2f}x |"
        )

    md_lines.extend(["", "## 2. Hasil Per Kondisi Eksperimen (Baseline, E1–E3)", ""])
    for model_name, cond_map in summary_by_condition.items():
        md_lines.extend(
            [
                f"### Model `{model_name}`",
                "",
                "| Kondisi | Sampel | N | S | D | I | WER (%) | CER (%) | Avg Latency (s) | Avg RTF |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for cond_name, agg in cond_map.items():
            md_lines.append(
                f"| {cond_name} | {agg['samples']} | {agg['ref_words']} | "
                f"{agg['substitutions']} | {agg['deletions']} | {agg['insertions']} | "
                f"**{agg['wer_pct']:.2f}%** | {agg['cer_pct']:.2f}% | "
                f"{agg['avg_infer_latency_sec']:.3f} | {agg['avg_rtf']:.2f}x |"
            )
        md_lines.append("")

    md_lines.extend(
        [
            "## 3. Contoh Output Transkripsi (Reference vs Hypothesis)",
            "",
            "| Sample ID | Kondisi | Model | WER (%) | Reference | System Output |",
            "| :--- | :--- | :--- | :---: | :--- | :--- |",
        ]
    )
    for r in results:
        ref_esc = r.reference_norm.replace("|", "\\|")
        hyp_esc = (r.hypothesis_norm or "*(kosong)*").replace("|", "\\|")
        md_lines.append(
            f"| `{r.sample_id}` | {r.condition} | `{r.model_size}` | "
            f"{r.wer * 100:.1f}% | {ref_esc} | {hyp_esc} |"
        )

    md_lines.extend(
        [
            "",
            "## 4. Tabel Error Analysis (Format Section 14 COMP6822001)",
            "",
            "| Sample ID | Kondisi | Model | Reference | System Output | Error Type |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    if errors:
        for err in errors[:60]:
            md_lines.append(
                f"| `{err.sample_id}` | {err.condition} | `{err.model_size}` | "
                f"{err.reference_span} | {err.hypothesis_span} | {err.error_type} |"
            )
        if len(errors) > 60:
            md_lines.append(
                f"\n*(Menampilkan 60 dari {len(errors)} total kesalahan; rincian lengkap ada di `summary_results.json`.)*"
            )
    else:
        md_lines.append("| - | - | - | *(Tidak ada error)* | - | Correct |")

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return csv_path, json_path, md_path


def run_evaluation(
    manifest_path: Path,
    models: list[str],
    *,
    eval_mode: str = "streaming",
    offline: bool = False,
    rms_threshold: float = RMS_SPEECH_THRESHOLD,
    output_dir: Path | None = None,
    engine_factory: Callable[[str], ASREngineProtocol] | None = None,
) -> tuple[Path, Path, Path]:
    """Menjalankan evaluasi lengkap seluruh manifest pada daftar `models`."""
    items = load_manifest(manifest_path)
    if not items:
        raise ValueError(f"Manifest kosong atau tidak valid: {manifest_path}")

    missing = [str(it.audio_path) for it in items if not it.audio_path.exists()]
    if missing:
        raise FileNotFoundError(
            "File audio berikut tidak ditemukan (rekam dulu dengan eval/record_dataset.py):\n  - "
            + "\n  - ".join(missing)
        )

    all_results: list[UtteranceEvalResult] = []
    all_errors: list[WordErrorItem] = []

    for model_size in models:
        if engine_factory is not None:
            engine = engine_factory(model_size)
            backend_name = getattr(engine, "backend_name", "custom")
        else:
            engine = LocalASREngine(model_size=model_size, local_files_only=offline)
            load_sec = engine.load()
            backend_name = engine.backend_name
            print(f"\n[Model: {model_size}] dimuat dalam {load_sec:.2f} dtk ({backend_name})")

        for idx, item in enumerate(items, start=1):
            res, errs = evaluate_utterance(
                item,
                engine,
                model_size=model_size,
                backend_name=backend_name,
                eval_mode=eval_mode,
                rms_threshold=rms_threshold,
            )
            all_results.append(res)
            all_errors.extend(errs)
            print(
                f"  ({idx:02d}/{len(items):02d}) {item.sample_id:<18} [{item.condition:<18}] "
                f"WER={res.wer*100:5.1f}% | S={res.substitutions} D={res.deletions} I={res.insertions} "
                f"| infer={res.avg_infer_latency_sec:.2f}s | RTF={res.avg_rtf:.2f}x"
            )

        if hasattr(engine, "unload"):
            engine.unload()

    target_dir = output_dir or (
        EVAL_DIR / "results" / f"eval_{eval_mode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    return write_evaluation_outputs(
        all_results,
        all_errors,
        output_dir=target_dir,
        manifest_path=manifest_path,
        eval_mode=eval_mode,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluasi Teknis Real-Time ASR LatihBicara (WER, CER, S/D/I, Latency, RTF)"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=EVAL_DIR / "manifest.csv",
        help="Path file CSV manifest (default: eval/manifest.csv)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=[DEFAULT_MODEL_SIZE],
        choices=list(AVAILABLE_MODELS),
        help="Daftar model lokal yang diuji (mis. --models base-id base small)",
    )
    parser.add_argument(
        "--mode",
        choices=["streaming", "batch"],
        default="streaming",
        help="Mode evaluasi: streaming (simulasi 100ms chunk, default) atau batch (full-file)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Paksa local_files_only=True agar 100% offline",
    )
    parser.add_argument(
        "--rms-threshold",
        type=float,
        default=RMS_SPEECH_THRESHOLD,
        help="Threshold Energy Gate RMS untuk simulasi streaming",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Folder output hasil evaluasi (default: eval/results/eval_<timestamp>)",
    )
    args = parser.parse_args()

    csv_path, json_path, md_path = run_evaluation(
        manifest_path=args.manifest,
        models=args.models,
        eval_mode=args.mode,
        offline=args.offline,
        rms_threshold=args.rms_threshold,
        output_dir=args.output_dir,
    )
    print("\n=== Evaluasi Selesai ===")
    print(f"  CSV rincian  : {csv_path}")
    print(f"  JSON ringkas : {json_path}")
    print(f"  Laporan MD   : {md_path}")


if __name__ == "__main__":
    main()
