"""Server Web Lokal LatihBicara berbasis FastAPI + WebSocket (100% Local ASR Inference).

Alur streaming:
Browser (AudioWorklet 16 kHz Float32 PCM, chunk 100 ms)
  ──WebSocket binary──▶ FastAPI Backend (per-session StreamingASRProcessor)
  ──Local CPU Lock────▶ LocalASREngine (`base-id` whisper.cpp / `base` & `small` faster-whisper)
  ──WebSocket JSON────▶ Browser (Live Transcript Final/Partial, Filler Highlight, WPM, Latency/RTF)
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from contextlib import asynccontextmanager
import csv
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import threading
import time
from typing import Any, Callable
import uuid

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, Field

from scripts.analyze_user_testing import generate_summary
from src.analytics.fillers import FillerReport, IndonesianFillerDetector, default_filler_terms
from src.analytics.metrics import MetricsSnapshot, SessionMetricsTracker, build_coaching_feedback
from src.asr.engine import LocalASREngine
from src.asr.streaming import ASREngineProtocol, StreamingASRProcessor, StreamingUpdate
from src.audio.stream import AudioChunk, compute_rms
from src.config import (
    ASR_CPU_THREADS,
    AVAILABLE_MODELS,
    DEFAULT_MODEL_SIZE,
    INTERVIEW_PROMPTS,
    MODEL_LABELS,
    PRESENTATION_PROMPTS,
    PROJECT_ROOT,
    RMS_SPEECH_THRESHOLD,
    SAMPLE_RATE,
)
from src.utils.exporter import SessionExportData, build_json_payload, render_txt_report

STATIC_DIR = Path(__file__).resolve().parent / "static"
FEEDBACK_CSV_PATH = PROJECT_ROOT / "docs" / "user_testing" / "user_testing_results.csv"
FEEDBACK_SUMMARY_PATH = PROJECT_ROOT / "docs" / "user_testing" / "user_testing_summary.md"

FEEDBACK_COLUMNS = [
    "user_id",
    "major",
    "semester",
    "environment",
    "ease_of_use",
    "responsiveness",
    "transcription_quality",
    "usefulness",
    "overall_satisfaction",
    "useful_features",
    "recognition_problems",
    "latency_problems",
    "usability_issues",
    "missing_features_and_suggestions",
]


class FeedbackSubmission(BaseModel):
    """Payload kuesioner User Testing LO-3 (Section 7 & 8 COMP6822001)."""

    major: str = Field(..., min_length=2, max_length=120)
    semester: str = Field(..., min_length=1, max_length=20)
    environment: str = Field(..., min_length=2, max_length=120)
    ease_of_use: int = Field(..., ge=1, le=5)
    responsiveness: int = Field(..., ge=1, le=5)
    transcription_quality: int = Field(..., ge=1, le=5)
    usefulness: int = Field(..., ge=1, le=5)
    overall_satisfaction: int = Field(..., ge=1, le=5)
    useful_features: str = Field(..., min_length=2, max_length=1000)
    recognition_problems: str = Field(default="-", max_length=1000)
    latency_problems: str = Field(default="-", max_length=1000)
    usability_issues: str = Field(default="-", max_length=1000)
    missing_features_and_suggestions: str = Field(default="-", max_length=1000)


class LocalEngineManager:
    """Pengelola singleton model ASR lokal dengan thread-lock agar aman di server WebSocket."""

    def __init__(
        self,
        engine_factory: Callable[[str], ASREngineProtocol] | None = None,
    ) -> None:
        self._engine_factory = engine_factory
        self._lock = threading.Lock()
        self._engine: Any = None
        self._model_size: str | None = None

    @property
    def active_model_size(self) -> str | None:
        return self._model_size

    @property
    def active_backend_name(self) -> str:
        if self._engine is None:
            return "belum dimuat"
        return str(getattr(self._engine, "backend_name", "local"))

    def ensure_loaded(self, model_size: str) -> tuple[Any, float, str]:
        """Memastikan model lokal `model_size` termuat di memori CPU (thread-safe)."""
        if model_size not in AVAILABLE_MODELS:
            raise ValueError(f"Model tidak dikenal: {model_size}")

        with self._lock:
            if self._engine is not None and self._model_size == model_size:
                return self._engine, 0.0, self.active_backend_name

            if self._engine is not None and hasattr(self._engine, "unload"):
                self._engine.unload()

            if self._engine_factory is not None:
                engine = self._engine_factory(model_size)
                load_sec = float(engine.load()) if hasattr(engine, "load") else 0.0
            else:
                engine = LocalASREngine(model_size=model_size)
                load_sec = engine.load()

            self._engine = engine
            self._model_size = model_size
            return engine, load_sec, self.active_backend_name

    def run_locked(self, fn: Callable[[], Any]) -> Any:
        """Menjalankan operasi inferensi `whisper.cpp` / `faster-whisper` secara eksklusif."""
        with self._lock:
            return fn()


def _serialize_metrics(snap: MetricsSnapshot) -> dict[str, Any]:
    return {
        "rolling_wpm": round(snap.rolling_wpm, 1),
        "session_wpm": round(snap.session_wpm, 1),
        "effective_wpm": round(snap.effective_wpm, 1),
        "pace_zone": {
            "code": snap.pace_zone.code,
            "label": snap.pace_zone.label,
            "color": snap.pace_zone.color,
        },
        "total_words": snap.total_words,
        "elapsed_sec": round(snap.elapsed_sec, 2),
        "speech_active_sec": round(snap.speech_active_sec, 2),
        "last_inference_latency_sec": round(snap.last_inference_latency_sec, 3),
        "avg_inference_latency_sec": round(snap.avg_inference_latency_sec, 3),
        "p95_inference_latency_sec": round(snap.p95_inference_latency_sec, 3),
        "last_e2e_latency_sec": round(snap.last_e2e_latency_sec, 3),
        "avg_e2e_latency_sec": round(snap.avg_e2e_latency_sec, 3),
        "last_rtf": round(snap.last_rtf, 3),
        "avg_rtf": round(snap.avg_rtf, 3),
        "total_inferences": snap.total_inferences,
    }


def _serialize_fillers(report: FillerReport) -> dict[str, Any]:
    return {
        "total_count": report.total_count,
        "total_words": report.total_words,
        "percentage": round(report.percentage, 1),
        "counts": report.counts,
        "top_fillers": [[term, count] for term, count in report.top_fillers],
        "matches": [
            {"term": m.term, "start": m.start, "end": m.end}
            for m in report.matches
        ],
    }


def _count_feedback_rows(csv_path: Path) -> int:
    if not csv_path.exists():
        return 0
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return sum(1 for row in reader if (row.get("user_id") or "").strip())


def create_app(
    *,
    preload_model: bool = True,
    engine_factory: Callable[[str], ASREngineProtocol] | None = None,
    feedback_csv_path: Path = FEEDBACK_CSV_PATH,
    feedback_summary_path: Path = FEEDBACK_SUMMARY_PATH,
) -> FastAPI:
    """Factory FastAPI app (memudahkan pengujian terisolasi tanpa bobot model berat)."""
    engine_manager = LocalEngineManager(engine_factory=engine_factory)
    sessions_store: OrderedDict[str, SessionExportData] = OrderedDict()
    sessions_lock = threading.Lock()
    feedback_lock = threading.Lock()

    def _store_session(session_id: str, data: SessionExportData) -> None:
        with sessions_lock:
            sessions_store[session_id] = data
            sessions_store.move_to_end(session_id)
            while len(sessions_store) > 30:
                sessions_store.popitem(last=False)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if preload_model:
            await asyncio.to_thread(engine_manager.ensure_loaded, DEFAULT_MODEL_SIZE)
        yield

    app = FastAPI(
        title="LatihBicara — Local Real-Time Indonesian Speaking Coach",
        version="2.0.0",
        lifespan=lifespan,
    )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/config")
    async def get_config() -> JSONResponse:
        return JSONResponse(
            {
                "app_name": "LatihBicara",
                "course": "COMP6822001 — Speech Recognition",
                "available_models": [
                    {"id": m, "label": MODEL_LABELS.get(m, m)} for m in AVAILABLE_MODELS
                ],
                "default_model": DEFAULT_MODEL_SIZE,
                "active_model": engine_manager.active_model_size,
                "active_backend": engine_manager.active_backend_name,
                "cpu_threads": ASR_CPU_THREADS,
                "sample_rate": SAMPLE_RATE,
                "rms_threshold": RMS_SPEECH_THRESHOLD,
                "default_fillers": default_filler_terms(),
                "prompts": {
                    "Presentasi": list(PRESENTATION_PROMPTS),
                    "Wawancara": list(INTERVIEW_PROMPTS),
                },
                "feedback_count": _count_feedback_rows(feedback_csv_path),
                "feedback_target_min": 5,
            }
        )

    @app.get("/api/sessions/{session_id}/export.txt")
    async def download_session_txt(session_id: str) -> PlainTextResponse:
        with sessions_lock:
            data = sessions_store.get(session_id)
        if data is None:
            raise HTTPException(status_code=404, detail="Sesi tidak ditemukan atau sudah kedaluwarsa.")
        content = render_txt_report(data)
        filename = f"latihbicara_sesi_{session_id[:8]}.txt"
        return PlainTextResponse(
            content=content,
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/sessions/{session_id}/export.json")
    async def download_session_json(session_id: str) -> JSONResponse:
        with sessions_lock:
            data = sessions_store.get(session_id)
        if data is None:
            raise HTTPException(status_code=404, detail="Sesi tidak ditemukan atau sudah kedaluwarsa.")
        payload = build_json_payload(data)
        filename = f"latihbicara_sesi_{session_id[:8]}.json"
        return JSONResponse(
            content=payload,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/feedback/count")
    async def get_feedback_count() -> JSONResponse:
        return JSONResponse(
            {
                "count": _count_feedback_rows(feedback_csv_path),
                "target_min": 5,
            }
        )

    @app.post("/api/feedback")
    async def submit_feedback(payload: FeedbackSubmission) -> JSONResponse:
        """Menyimpan respons User Testing nyata langsung ke CSV & memperbarui rekap LO-3."""
        def _write() -> tuple[str, int]:
            with feedback_lock:
                feedback_csv_path.parent.mkdir(parents=True, exist_ok=True)
                existing_count = _count_feedback_rows(feedback_csv_path)
                user_id = f"U{existing_count + 1}"
                write_header = not feedback_csv_path.exists() or feedback_csv_path.stat().st_size == 0

                with feedback_csv_path.open("a", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=FEEDBACK_COLUMNS)
                    if write_header:
                        writer.writeheader()
                    writer.writerow(
                        {
                            "user_id": user_id,
                            "major": payload.major.strip(),
                            "semester": payload.semester.strip(),
                            "environment": payload.environment.strip(),
                            "ease_of_use": payload.ease_of_use,
                            "responsiveness": payload.responsiveness,
                            "transcription_quality": payload.transcription_quality,
                            "usefulness": payload.usefulness,
                            "overall_satisfaction": payload.overall_satisfaction,
                            "useful_features": payload.useful_features.strip() or "-",
                            "recognition_problems": payload.recognition_problems.strip() or "-",
                            "latency_problems": payload.latency_problems.strip() or "-",
                            "usability_issues": payload.usability_issues.strip() or "-",
                            "missing_features_and_suggestions": (
                                payload.missing_features_and_suggestions.strip() or "-"
                            ),
                        }
                    )

                total, _ = generate_summary(feedback_csv_path, feedback_summary_path)
                return user_id, total

        user_id, total_count = await asyncio.to_thread(_write)
        return JSONResponse(
            {
                "status": "ok",
                "user_id": user_id,
                "total_responses": total_count,
                "target_min": 5,
            }
        )

    @app.websocket("/ws/stream")
    async def websocket_stream(ws: WebSocket) -> None:
        await ws.accept()

        session_id = uuid.uuid4().hex
        session_ts = datetime.now().isoformat(timespec="seconds")
        practice_mode = "Presentasi"
        prompt_text = ""
        model_size = DEFAULT_MODEL_SIZE
        backend_name = engine_manager.active_backend_name

        filler_detector = IndonesianFillerDetector()
        metrics_tracker = SessionMetricsTracker()
        processor: StreamingASRProcessor | None = None

        chunk_queue: asyncio.Queue[AudioChunk | None] = asyncio.Queue(maxsize=150)
        worker_task: asyncio.Task[None] | None = None
        last_final_text = ""
        last_partial_text = ""

        async def _send_json_safe(data: dict[str, Any]) -> None:
            try:
                await ws.send_json(data)
            except Exception:
                pass

        async def _emit_update(upd: StreamingUpdate, *, is_summary: bool = False) -> None:
            nonlocal last_final_text, last_partial_text
            last_final_text = upd.final_text
            last_partial_text = upd.partial_text
            snap = metrics_tracker.record_update(upd)
            full_text = upd.full_text
            fillers = filler_detector.analyze(full_text)

            await _send_json_safe(
                {
                    "type": "transcript",
                    "session_id": session_id,
                    "event_type": upd.event_type,
                    "final_text": upd.final_text,
                    "partial_text": upd.partial_text,
                    "full_text": full_text,
                    "metrics": _serialize_metrics(snap),
                    "fillers": _serialize_fillers(fillers),
                }
            )
            if is_summary:
                await _emit_summary(full_text, snap, fillers)

        async def _emit_summary(
            full_text: str,
            snap: MetricsSnapshot,
            fillers: FillerReport,
        ) -> None:
            export_data = SessionExportData(
                timestamp_iso=session_ts,
                practice_mode=practice_mode,
                prompt_text=prompt_text,
                model_size=model_size,
                backend_name=backend_name,
                cpu_threads=ASR_CPU_THREADS,
                transcript=full_text,
                metrics=snap,
                fillers=fillers,
                filler_terms_used=filler_detector.terms,
                inference_logs=metrics_tracker.inference_logs,
            )
            _store_session(session_id, export_data)
            coaching = build_coaching_feedback(
                snap,
                fillers.total_count,
                fillers.percentage,
                fillers.top_fillers,
            )
            await _send_json_safe(
                {
                    "type": "summary",
                    "session_id": session_id,
                    "practice_mode": practice_mode,
                    "model_size": model_size,
                    "backend": backend_name,
                    "transcript": full_text,
                    "metrics": _serialize_metrics(snap),
                    "fillers": _serialize_fillers(fillers),
                    "coaching_feedback": coaching,
                }
            )

        async def _inference_loop(active_proc: StreamingASRProcessor) -> None:
            try:
                while True:
                    first = await chunk_queue.get()
                    if first is None:
                        break

                    active_proc.append_chunk(first)
                    # Kuras seluruh chunk tertunda agar inferensi selalu mengejar real-time
                    stop_requested = False
                    while True:
                        try:
                            nxt = chunk_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                        if nxt is None:
                            stop_requested = True
                            break
                        active_proc.append_chunk(nxt)

                    if active_proc.will_infer():
                        await _send_json_safe(
                            {"type": "status", "state": "processing", "status": "Memproses..."}
                        )
                        upd = await asyncio.to_thread(
                            engine_manager.run_locked, active_proc.step
                        )
                        if upd is not None:
                            await _emit_update(upd)
                        if not stop_requested:
                            await _send_json_safe(
                                {
                                    "type": "status",
                                    "state": "listening",
                                    "status": "Mendengarkan (Listening)",
                                }
                            )

                    if stop_requested:
                        break

                # Flush akhir saat sesi dihentikan
                metrics_tracker.stop_session()
                await _send_json_safe(
                    {"type": "status", "state": "processing", "status": "Menyelesaikan transkrip..."}
                )
                final_upd = await asyncio.to_thread(engine_manager.run_locked, active_proc.flush)
                if final_upd is not None:
                    await _emit_update(final_upd, is_summary=True)
                else:
                    full_text = " ".join(
                        p for p in (last_final_text, last_partial_text) if p
                    ).strip()
                    snap = metrics_tracker.snapshot()
                    fillers = filler_detector.analyze(full_text)
                    await _emit_summary(full_text, snap, fillers)

                await _send_json_safe({"type": "status", "state": "done", "status": "Selesai"})
            except asyncio.CancelledError:
                return
            except Exception as exc:
                await _send_json_safe({"type": "error", "message": f"Error inferensi lokal: {exc}"})

        try:
            while True:
                message = await ws.receive()
                if message.get("type") == "websocket.disconnect":
                    break

                raw_bytes = message.get("bytes")
                if raw_bytes is not None:
                    if processor is None or worker_task is None or worker_task.done():
                        continue
                    # 16 kHz mono Float32Array PCM dari AudioWorklet browser
                    usable_len = len(raw_bytes) - (len(raw_bytes) % 4)
                    if usable_len <= 0:
                        continue
                    samples = np.frombuffer(raw_bytes[:usable_len], dtype="<f4").copy()
                    chunk = AudioChunk(
                        samples=samples,
                        rms=compute_rms(samples),
                        wall_time=time.perf_counter(),
                        duration_sec=samples.size / float(SAMPLE_RATE),
                    )
                    if chunk_queue.full():
                        try:
                            chunk_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            pass
                    await chunk_queue.put(chunk)
                    continue

                raw_text = message.get("text")
                if raw_text is None:
                    continue

                import json

                try:
                    cmd = json.loads(raw_text)
                except json.JSONDecodeError:
                    continue

                msg_type = cmd.get("type")
                if msg_type == "start":
                    # Hentikan worker lama bila masih berjalan
                    if worker_task is not None and not worker_task.done():
                        worker_task.cancel()
                        try:
                            await worker_task
                        except asyncio.CancelledError:
                            pass

                    session_id = uuid.uuid4().hex
                    session_ts = datetime.now().isoformat(timespec="seconds")
                    practice_mode = str(cmd.get("practice_mode") or "Presentasi")
                    prompt_text = str(cmd.get("prompt_text") or "")
                    requested_model = str(cmd.get("model_size") or DEFAULT_MODEL_SIZE)
                    rms_threshold = float(cmd.get("rms_threshold", RMS_SPEECH_THRESHOLD))
                    custom_fillers = cmd.get("filler_terms")
                    if isinstance(custom_fillers, list):
                        filler_detector.set_terms([str(x) for x in custom_fillers])

                    await _send_json_safe(
                        {
                            "type": "status",
                            "state": "loading",
                            "status": f"Memuat model lokal ({requested_model})...",
                        }
                    )
                    try:
                        engine, load_sec, backend_name = await asyncio.to_thread(
                            engine_manager.ensure_loaded, requested_model
                        )
                        model_size = requested_model
                    except Exception as exc:
                        await _send_json_safe(
                            {"type": "error", "message": f"Gagal memuat model '{requested_model}': {exc}"}
                        )
                        continue

                    while not chunk_queue.empty():
                        try:
                            chunk_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break

                    last_final_text = ""
                    last_partial_text = ""
                    metrics_tracker.start_session()
                    processor = StreamingASRProcessor(
                        engine=engine,
                        rms_threshold=rms_threshold,
                    )
                    worker_task = asyncio.create_task(_inference_loop(processor))

                    await _send_json_safe(
                        {
                            "type": "ready",
                            "session_id": session_id,
                            "model_size": model_size,
                            "backend": backend_name,
                            "load_time_sec": round(load_sec, 2),
                        }
                    )
                    await _send_json_safe(
                        {
                            "type": "status",
                            "state": "listening",
                            "status": "Mendengarkan (Listening)",
                        }
                    )

                elif msg_type == "config":
                    if "rms_threshold" in cmd and processor is not None:
                        processor.rms_threshold = float(cmd["rms_threshold"])
                    if isinstance(cmd.get("filler_terms"), list):
                        filler_detector.set_terms([str(x) for x in cmd["filler_terms"]])
                        full_text = " ".join(
                            p for p in (last_final_text, last_partial_text) if p
                        ).strip()
                        await _send_json_safe(
                            {
                                "type": "fillers_updated",
                                "fillers": _serialize_fillers(filler_detector.analyze(full_text)),
                            }
                        )

                elif msg_type == "stop":
                    if worker_task is not None and not worker_task.done():
                        await chunk_queue.put(None)
                        await worker_task
                    worker_task = None

        except WebSocketDisconnect:
            pass
        finally:
            if worker_task is not None and not worker_task.done():
                worker_task.cancel()
                try:
                    await worker_task
                except asyncio.CancelledError:
                    pass

    return app


app = create_app(preload_model=True)
