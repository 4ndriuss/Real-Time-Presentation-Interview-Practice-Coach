(() => {
  "use strict";

  const state = {
    config: null,
    practiceMode: "Presentasi",
    currentPrompt: "",
    selectedModel: "base-id",
    rmsThreshold: 0.016,
    fillerTerms: [],
    defaultFillers: [],
    isRecording: false,
    sessionId: null,
    lastSummary: null,
    finalText: "",
    partialText: "",
    lastFillers: null,
    startPerfMs: 0,
    speechActiveSec: 0,
    timerId: null,
    ws: null,
    audioCtx: null,
    mediaStream: null,
    workletNode: null,
    zeroGain: null,
  };

  const LIKERT_QUESTIONS = [
    { key: "ease_of_use", title: "Ease of Use", desc: "Antarmuka mudah dipahami dan dioperasikan" },
    { key: "responsiveness", title: "Responsiveness", desc: "Transkrip muncul dan diperbarui dengan cepat" },
    { key: "transcription_quality", title: "Transcription Quality", desc: "Ketepatan transkrip Bahasa Indonesia" },
    { key: "usefulness", title: "Usefulness for Practice", desc: "Manfaat indikator WPM, filler, dan ringkasan" },
    { key: "overall_satisfaction", title: "Overall Satisfaction", desc: "Kepuasan keseluruhan menggunakan LatihBicara" },
  ];

  const PACE_LABELS = {
    insufficient: "Menunggu",
    slow: "Terlalu Lambat",
    ideal: "Ideal",
    fast: "Terlalu Cepat",
  };

  const $ = (id) => document.getElementById(id);

  // Top bar & stage refs
  const statusPill = $("status-pill");
  const statusText = $("status-text");
  const modelSelect = $("model-select");
  const alertBanner = $("alert-banner");
  const promptModeLabel = $("prompt-mode-label");
  const promptTextEl = $("prompt-text");
  const transcriptViewport = $("transcript-viewport");
  const fillerStripEl = $("filler-strip");
  const wordCountBadge = $("word-count-badge");
  const footerModel = $("footer-model");

  // Cue dock refs
  const btnToggle = $("btn-toggle");
  const btnToggleLabel = $("btn-toggle-label");
  const btnReset = $("btn-reset");
  const btnSummary = $("btn-summary");
  const btnExportTxt = $("btn-export-txt");
  const btnExportJson = $("btn-export-json");
  const btnSettings = $("btn-settings");
  const btnFeedback = $("btn-feedback");
  const feedbackBadge = $("feedback-badge");

  const kpiWpm = $("kpi-wpm");
  const kpiPaceBadge = $("kpi-pace-badge");
  const kpiWpmSub = $("kpi-wpm-sub");
  const paceMarker = $("pace-marker");

  const kpiFillers = $("kpi-fillers");
  const kpiFillersPct = $("kpi-fillers-pct");
  const kpiFillersTop = $("kpi-fillers-top");

  const kpiLatency = $("kpi-latency");
  const kpiDuration = $("kpi-duration");
  const micMeterFill = $("mic-meter-fill");
  const micThresholdMark = $("mic-threshold-mark");
  const kpiMicSub = $("kpi-mic-sub");

  // Dialog refs
  const settingsDialog = $("settings-dialog");
  const summaryDialog = $("summary-dialog");
  const feedbackDialog = $("feedback-dialog");

  function showAlert(message) {
    if (!message) {
      alertBanner.hidden = true;
      alertBanner.textContent = "";
      return;
    }
    alertBanner.textContent = message;
    alertBanner.hidden = false;
  }

  function formatMMSS(sec) {
    const total = Math.max(0, Math.round(sec || 0));
    const m = Math.floor(total / 60);
    const s = total % 60;
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }

  function setStatus(text, stateKey) {
    statusText.textContent = text;
    statusPill.dataset.state = stateKey || "idle";
  }

  function updateThresholdMarker() {
    const pct = Math.min(95, Math.max(4, (state.rmsThreshold / 0.12) * 100));
    micThresholdMark.style.left = `${pct.toFixed(1)}%`;
  }

  // ---- Top-Layer Dialog Animation & Light-Dismiss Fallbacks (Modern Web Guidance) ----
  let supportsDisplayTransition;
  function canTransitionDisplay() {
    if (supportsDisplayTransition !== undefined) return supportsDisplayTransition;
    if (!window.CSS?.supports?.("transition-behavior", "allow-discrete") || !document.body) {
      return false;
    }
    const probe = document.createElement("div");
    probe.style.cssText = "transition: display 1s allow-discrete !important; display: block;";
    document.body.appendChild(probe);
    getComputedStyle(probe).display;
    probe.style.display = "none";
    supportsDisplayTransition = getComputedStyle(probe).display === "block";
    probe.remove();
    return supportsDisplayTransition;
  }

  function supportsTopLayerExit() {
    return Boolean(window.CSS?.supports?.("overlay", "auto") && canTransitionDisplay());
  }

  async function closeTopLayer(dialog) {
    if (!dialog || !dialog.open) return;
    if (!supportsTopLayerExit()) {
      dialog.setAttribute("data-closing", "");
      const animations = dialog.getAnimations ? dialog.getAnimations({ subtree: true }) : [];
      if (animations.length > 0) {
        await Promise.race([
          Promise.allSettled(animations.map((a) => a.finished)),
          new Promise((resolve) => setTimeout(resolve, 600)),
        ]);
      }
      if (!dialog.hasAttribute("data-closing")) return;
      dialog.removeAttribute("data-closing");
    }
    dialog.close();
  }

  function initDialogs() {
    const dialogs = [settingsDialog, summaryDialog, feedbackDialog];

    for (const dialog of dialogs) {
      dialog.addEventListener("cancel", (e) => {
        if (!supportsTopLayerExit()) {
          e.preventDefault();
          closeTopLayer(dialog);
        }
      });
    }

    document.querySelectorAll("[data-close-dialog]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = $(btn.dataset.closeDialog);
        if (target) closeTopLayer(target);
      });
    });

    // Safari fallback for closedby="any"
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const isOutside = (e, dialog) => {
        const r = dialog.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      for (const dialog of document.querySelectorAll('dialog[closedby="any"]')) {
        let pressedOutside = false;
        dialog.addEventListener("pointerdown", (e) => {
          pressedOutside = isOutside(e, dialog);
        });
        dialog.addEventListener("pointerup", (e) => {
          if (pressedOutside && isOutside(e, dialog)) closeTopLayer(dialog);
        });
      }
    }
  }

  // ---- Safe DOM Rendering for Stage Transcript & Filler Highlighting ----
  function renderTranscript(finalText, partialText, matches) {
    transcriptViewport.replaceChildren();
    const hasFinal = Boolean(finalText);
    const hasPartial = Boolean(partialText);

    if (!hasFinal && !hasPartial) {
      const box = document.createElement("div");
      box.className = "empty-stage";

      const lead = document.createElement("p");
      lead.className = "empty-lead";
      const desc = document.createElement("p");
      desc.className = "empty-desc";

      if (state.isRecording) {
        lead.textContent = "Mikrofon aktif — silakan mulai berbicara sekarang.";
        desc.textContent =
          "Kata pertama akan muncul otomatis di sini dalam kurang dari satu detik saat suara terdeteksi.";
      } else {
        lead.append(
          document.createTextNode("Tekan "),
          Object.assign(document.createElement("strong"), { textContent: "Mulai Latihan" }),
          document.createTextNode(" dan bicaralah dengan tempo alami dalam Bahasa Indonesia.")
        );
        desc.append(
          document.createTextNode("Transkrip langsung akan mengalir di lembar ini—teks "),
          Object.assign(document.createElement("strong"), { textContent: "final" }),
          document.createTextNode(" berwarna tegas, teks "),
          Object.assign(document.createElement("em"), { textContent: "parsial" }),
          document.createTextNode(" masih menyesuaikan, dan kata pengisi disorot seperti stabilo kuning.")
        );
      }

      box.append(lead, desc);
      transcriptViewport.append(box);
      return;
    }

    const flow = document.createElement("div");
    flow.className = "transcript-flow";

    const fullText = hasFinal && hasPartial ? `${finalText} ${partialText}` : (finalText || partialText);
    const finalEnd = hasFinal ? finalText.length : 0;
    const sortedMatches = (matches || []).slice().sort((a, b) => a.start - b.start);

    const appendRange = (start, end, isFiller) => {
      if (end <= start) return;
      const splitPoint = hasFinal && hasPartial ? finalEnd : -1;
      const segments = [];
      if (splitPoint > start && splitPoint < end) {
        segments.push({ s: start, e: splitPoint, partial: false });
        segments.push({ s: splitPoint, e: end, partial: true });
      } else {
        segments.push({
          s: start,
          e: end,
          partial: hasPartial && (!hasFinal || start > finalEnd),
        });
      }

      for (const seg of segments) {
        const chunk = fullText.slice(seg.s, seg.e);
        if (!chunk) continue;
        if (isFiller) {
          const mark = document.createElement("mark");
          mark.className = seg.partial ? "filler-mark is-partial" : "filler-mark";
          mark.textContent = chunk;
          flow.append(mark);
        } else {
          const span = document.createElement("span");
          span.className = seg.partial ? "tr-partial" : "tr-final";
          span.textContent = chunk;
          flow.append(span);
        }
      }
    };

    let cursor = 0;
    for (const m of sortedMatches) {
      const s = Math.max(cursor, m.start);
      const e = Math.min(fullText.length, m.end);
      if (s > cursor) appendRange(cursor, s, false);
      if (e > s) appendRange(s, e, true);
      cursor = Math.max(cursor, e);
    }
    if (cursor < fullText.length) {
      appendRange(cursor, fullText.length, false);
    }

    if (state.isRecording) {
      const caret = document.createElement("span");
      caret.className = "live-caret";
      caret.setAttribute("aria-hidden", "true");
      flow.append(caret);
    }

    transcriptViewport.append(flow);
    transcriptViewport.scrollTop = transcriptViewport.scrollHeight;
  }

  function renderFillerStrip(fillers) {
    fillerStripEl.replaceChildren();
    const counts = fillers && fillers.counts ? Object.entries(fillers.counts) : [];
    if (counts.length === 0) {
      const empty = document.createElement("span");
      empty.className = "filler-strip-empty";
      empty.textContent =
        "Belum ada filler words terdeteksi (target: kayak, gitu, jadi, sebenernya, apa namanya).";
      fillerStripEl.append(empty);
      return;
    }

    for (const [term, count] of counts) {
      const chip = document.createElement("span");
      chip.className = "filler-chip";

      const termEl = document.createElement("span");
      termEl.className = "filler-chip-term";
      termEl.textContent = term;

      const countEl = document.createElement("span");
      countEl.className = "filler-chip-count tabular";
      countEl.textContent = `${count}x`;

      chip.append(termEl, countEl);
      fillerStripEl.append(chip);
    }
  }

  function updateKPIs(metrics, fillers) {
    if (metrics) {
      const rolling = Math.round(metrics.rolling_wpm || 0);
      const session = Math.round(metrics.session_wpm || 0);
      const zoneCode = metrics.pace_zone?.code || "insufficient";

      kpiWpm.textContent = String(rolling);
      kpiPaceBadge.dataset.zone = zoneCode;
      kpiPaceBadge.textContent = PACE_LABELS[zoneCode] || metrics.pace_zone?.label || "Menunggu";
      kpiWpmSub.textContent = `Sesi ${session}`;

      // Map 0..220 WPM onto the 11fr (0-110) / 4fr (110-150) / 7fr (150-220) pace ribbon
      if (zoneCode !== "insufficient" && rolling > 0) {
        const pct = Math.min(98, Math.max(2, (rolling / 220) * 100));
        paceMarker.style.left = `${pct.toFixed(1)}%`;
        paceMarker.dataset.active = "true";
      } else {
        paceMarker.dataset.active = "false";
      }

      const lastInfer = (metrics.last_inference_latency_sec || 0).toFixed(2);
      const avgInfer = (metrics.avg_inference_latency_sec || 0).toFixed(2);
      const p95Infer = (metrics.p95_inference_latency_sec || 0).toFixed(2);
      const lastRtf = (metrics.last_rtf || 0).toFixed(2);

      kpiLatency.textContent = `${lastInfer} s · ${lastRtf}x`;
      kpiLatency.title = `Terakhir ${lastInfer} s | Rata-rata ${avgInfer} s | P95 ${p95Infer} s | RTF ${lastRtf}x`;
      state.speechActiveSec = metrics.speech_active_sec || 0;
    }

    if (fillers) {
      const total = fillers.total_count || 0;
      const pct = Number(fillers.percentage || 0);
      const words = fillers.total_words || 0;

      kpiFillers.textContent = String(total);
      kpiFillersPct.textContent = `${pct.toFixed(1)}%`;
      kpiFillersPct.dataset.level = total === 0 ? "clean" : pct <= 5 ? "watch" : "high";

      const top = fillers.top_fillers || [];
      kpiFillersTop.textContent = top.length
        ? "Sering: " + top.slice(0, 2).map(([t, c]) => `${t} (${c}x)`).join(", ")
        : "Belum ada terdeteksi";

      wordCountBadge.textContent = `${words} kata`;
      renderFillerStrip(fillers);
    }
  }

  function updateMicMeter(rms) {
    const level = state.isRecording ? Math.min(1, Math.max(0, rms / 0.12)) : 0;
    micMeterFill.style.width = `${(level * 100).toFixed(1)}%`;

    if (!state.isRecording) {
      micMeterFill.style.backgroundColor = "#8c8478";
      kpiMicSub.textContent = `Aktif ${formatMMSS(state.speechActiveSec)}`;
      return;
    }

    if (level > 0.85) {
      micMeterFill.style.backgroundColor = "var(--live)";
    } else if (rms >= state.rmsThreshold) {
      micMeterFill.style.backgroundColor = "var(--brand)";
    } else {
      micMeterFill.style.backgroundColor = "#9c9487";
    }
    kpiMicSub.textContent = `RMS ${rms.toFixed(3)} · Aktif ${formatMMSS(state.speechActiveSec)}`;
  }

  function updateFooter(modelId, backendName) {
    const threads = state.config ? state.config.cpu_threads : 8;
    const found = (state.config?.available_models || []).find((m) => m.id === modelId);
    const label = found ? found.label : modelId;
    footerModel.textContent = `Model lokal: ${label} · ${backendName || "local"} · ${threads} threads · 100% Offline`;
  }

  // ---- AudioWorklet + WebSocket Real-Time Streaming ----
  async function startSession() {
    showAlert("");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showAlert(
        "Akses mikrofon tidak tersedia pada alamat ini. Buka melalui http://127.0.0.1:8000 atau link HTTPS tunnel (cloudflared)."
      );
      return;
    }

    btnToggle.disabled = true;
    setStatus("Meminta izin mikrofon…", "loading");

    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: false,
          autoGainControl: true,
        },
      });
    } catch (err) {
      btnToggle.disabled = false;
      setStatus("Izin mikrofon ditolak", "error");
      showAlert(`Gagal mengakses mikrofon: ${err.message || err}`);
      return;
    }

    state.mediaStream = stream;
    const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${wsProto}//${window.location.host}/ws/stream`;
    const ws = new WebSocket(wsUrl);
    ws.binaryType = "arraybuffer";
    state.ws = ws;

    ws.onopen = () => {
      ws.send(
        JSON.stringify({
          type: "start",
          model_size: state.selectedModel,
          practice_mode: state.practiceMode,
          prompt_text: state.currentPrompt,
          rms_threshold: state.rmsThreshold,
          filler_terms: state.fillerTerms,
        })
      );
    };

    ws.onmessage = async (event) => {
      let msg;
      try {
        msg = JSON.parse(event.data);
      } catch {
        return;
      }

      if (msg.type === "status") {
        const label =
          msg.state === "listening"
            ? "Mendengarkan"
            : msg.state === "processing"
              ? "Memproses…"
              : msg.state === "done"
                ? "Selesai"
                : msg.status || "Siap";
        setStatus(label, msg.state || "idle");
      } else if (msg.type === "ready") {
        state.sessionId = msg.session_id;
        state.finalText = "";
        state.partialText = "";
        state.lastFillers = null;
        state.speechActiveSec = 0;
        state.lastSummary = null;
        updateFooter(msg.model_size, msg.backend);
        await beginAudioCapture(stream, ws);
      } else if (msg.type === "transcript") {
        state.finalText = msg.final_text || "";
        state.partialText = msg.partial_text || "";
        state.lastFillers = msg.fillers;
        renderTranscript(state.finalText, state.partialText, msg.fillers?.matches || []);
        updateKPIs(msg.metrics, msg.fillers);
      } else if (msg.type === "fillers_updated") {
        state.lastFillers = msg.fillers;
        renderTranscript(state.finalText, state.partialText, msg.fillers?.matches || []);
        updateKPIs(null, msg.fillers);
      } else if (msg.type === "summary") {
        state.lastSummary = msg;
        state.sessionId = msg.session_id;
        btnSummary.disabled = false;
        btnExportTxt.disabled = false;
        btnExportJson.disabled = false;
        updateKPIs(msg.metrics, msg.fillers);
        finishUIStop();
        renderTranscript(state.finalText, "", msg.fillers?.matches || []);
        if (msg.metrics && msg.metrics.total_words > 0) {
          openSummaryDialog(msg);
        }
      } else if (msg.type === "error") {
        showAlert(msg.message || "Terjadi kesalahan pada server ASR lokal.");
        setStatus("Kesalahan", "error");
        stopAudioCapture();
        finishUIStop();
      }
    };

    ws.onerror = () => {
      showAlert("Koneksi WebSocket ke server lokal terputus.");
      setStatus("Terputus", "error");
      stopAudioCapture();
      finishUIStop();
    };

    ws.onclose = () => {
      if (state.isRecording) {
        stopAudioCapture();
        finishUIStop();
      }
    };
  }

  async function beginAudioCapture(stream, ws) {
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioCtx();
      await ctx.audioWorklet.addModule("/static/pcm-worklet.js");

      const source = ctx.createMediaStreamSource(stream);
      const worklet = new AudioWorkletNode(ctx, "pcm-16k-processor", {
        processorOptions: {
          targetSampleRate: state.config?.sample_rate || 16000,
          chunkSamples: 1600,
        },
      });
      const zeroGain = ctx.createGain();
      zeroGain.gain.value = 0;

      worklet.port.onmessage = (e) => {
        const { pcm, rms } = e.data;
        updateMicMeter(rms);
        if (ws.readyState === WebSocket.OPEN && state.isRecording) {
          ws.send(pcm);
        }
      };

      source.connect(worklet);
      worklet.connect(zeroGain);
      zeroGain.connect(ctx.destination);

      state.audioCtx = ctx;
      state.workletNode = worklet;
      state.zeroGain = zeroGain;
      state.isRecording = true;
      state.startPerfMs = performance.now();

      btnToggle.disabled = false;
      btnToggle.dataset.recording = "true";
      btnToggleLabel.textContent = "Berhenti";
      modelSelect.disabled = true;
      btnSummary.disabled = true;
      btnExportTxt.disabled = true;
      btnExportJson.disabled = true;

      renderTranscript("", "", []);
      renderFillerStrip(null);
      updateKPIs(
        {
          rolling_wpm: 0,
          session_wpm: 0,
          pace_zone: { code: "insufficient", label: "Menunggu" },
          last_inference_latency_sec: 0,
          avg_inference_latency_sec: 0,
          p95_inference_latency_sec: 0,
          last_rtf: 0,
          speech_active_sec: 0,
        },
        { total_count: 0, total_words: 0, percentage: 0, counts: {}, top_fillers: [] }
      );

      clearInterval(state.timerId);
      state.timerId = setInterval(() => {
        if (!state.isRecording) return;
        const elapsed = (performance.now() - state.startPerfMs) / 1000;
        kpiDuration.textContent = formatMMSS(elapsed);
      }, 200);
    } catch (err) {
      showAlert(`Gagal memulai AudioWorklet mikrofon: ${err.message || err}`);
      setStatus("Gagal Audio", "error");
      stopAudioCapture();
      finishUIStop();
    }
  }

  function stopAudioCapture() {
    state.isRecording = false;
    clearInterval(state.timerId);
    state.timerId = null;

    if (state.workletNode) {
      try { state.workletNode.disconnect(); } catch {}
      state.workletNode = null;
    }
    if (state.zeroGain) {
      try { state.zeroGain.disconnect(); } catch {}
      state.zeroGain = null;
    }
    if (state.audioCtx) {
      try { state.audioCtx.close(); } catch {}
      state.audioCtx = null;
    }
    if (state.mediaStream) {
      for (const track of state.mediaStream.getTracks()) track.stop();
      state.mediaStream = null;
    }
    updateMicMeter(0);
  }

  function stopSession() {
    if (!state.isRecording) return;
    stopAudioCapture();
    btnToggle.disabled = true;
    btnToggleLabel.textContent = "Menyelesaikan…";
    setStatus("Menyelesaikan…", "processing");

    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({ type: "stop" }));
    } else {
      finishUIStop();
    }
  }

  function finishUIStop() {
    btnToggle.disabled = false;
    btnToggle.dataset.recording = "false";
    btnToggleLabel.textContent = "Mulai Latihan";
    modelSelect.disabled = false;
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      try { state.ws.close(); } catch {}
    }
    state.ws = null;
  }

  function resetSession() {
    if (state.isRecording) {
      stopAudioCapture();
      finishUIStop();
    }
    state.sessionId = null;
    state.lastSummary = null;
    state.finalText = "";
    state.partialText = "";
    state.speechActiveSec = 0;
    kpiDuration.textContent = "00:00";
    btnSummary.disabled = true;
    btnExportTxt.disabled = true;
    btnExportJson.disabled = true;
    renderTranscript("", "", []);
    renderFillerStrip(null);
    updateKPIs(
      {
        rolling_wpm: 0,
        session_wpm: 0,
        pace_zone: { code: "insufficient", label: "Menunggu" },
        last_inference_latency_sec: 0,
        avg_inference_latency_sec: 0,
        p95_inference_latency_sec: 0,
        last_rtf: 0,
        speech_active_sec: 0,
      },
      { total_count: 0, total_words: 0, percentage: 0, counts: {}, top_fillers: [] }
    );
    updateMicMeter(0);
    setStatus("Siap", "idle");
    showAlert("");
  }

  // ---- Modals & Export ----
  function openSummaryDialog(summary) {
    if (!summary) return;
    const m = summary.metrics;
    const f = summary.fillers;
    const zoneLabel = PACE_LABELS[m.pace_zone?.code] || m.pace_zone?.label || "-";

    $("summary-meta").textContent =
      `Mode ${summary.practice_mode} · Model lokal ${summary.model_size} (${summary.backend})`;
    $("sum-wpm").textContent = `${Math.round(m.session_wpm)} WPM`;
    $("sum-wpm-detail").textContent = `Zona ${zoneLabel} · Aktif ${Math.round(m.effective_wpm)} WPM`;
    $("sum-words").textContent = `${m.total_words} kata`;
    $("sum-duration-detail").textContent =
      `Durasi ${formatMMSS(m.elapsed_sec)} · Bicara aktif ${formatMMSS(m.speech_active_sec)}`;
    $("sum-fillers").textContent = `${f.total_count} kali (${f.percentage.toFixed(1)}%)`;
    $("sum-fillers-detail").textContent = f.top_fillers?.length
      ? "Terbanyak: " + f.top_fillers.slice(0, 3).map(([t, c]) => `${t} (${c}x)`).join(", ")
      : "Tidak ada filler words terdeteksi";
    $("sum-latency").textContent = `${m.avg_inference_latency_sec.toFixed(2)} s · ${m.avg_rtf.toFixed(2)}x`;
    $("sum-latency-detail").textContent =
      `P95 ${m.p95_inference_latency_sec.toFixed(2)} s · ${m.total_inferences} siklus inferensi`;
    $("sum-coaching").textContent = summary.coaching_feedback || "";
    summaryDialog.showModal();
  }

  function triggerDownload(kind) {
    if (!state.sessionId) return;
    const a = document.createElement("a");
    a.href = `/api/sessions/${encodeURIComponent(state.sessionId)}/export.${kind}`;
    a.download = `latihbicara_sesi_${state.sessionId.slice(0, 8)}.${kind}`;
    document.body.append(a);
    a.click();
    a.remove();
  }

  // ---- Native Range Slider Track Sync (Modern Web Guidance) ----
  function syncSliderVisual(slider) {
    const val = Number(slider.value);
    slider.style.setProperty("--attr-min", slider.min || "0.005");
    slider.style.setProperty("--attr-max", slider.max || "0.050");
    slider.style.setProperty("--control-value", slider.value);
    slider.setAttribute("aria-valuetext", `${val.toFixed(3)} RMS`);
  }

  // ---- Accessible Form Validation (:user-invalid + ARIA sync per Modern Web Guidance) ----
  function initFormValidation(form) {
    const announcer = document.createElement("div");
    announcer.setAttribute("aria-live", "polite");
    announcer.className = "visually-hidden";
    document.body.append(announcer);

    let announceTimer;
    let announcedField;
    const flagged = new WeakSet();
    const announced = new WeakSet();
    const dirtyState = new WeakMap();
    const supportsUserInvalid = CSS.supports("selector(:user-invalid)");

    const linkError = (el, shown) => {
      const errorId = el.dataset.error;
      if (!errorId) return;
      const ids = (el.getAttribute("aria-describedby") || "")
        .split(/\s+/)
        .filter((id) => id && id !== errorId);
      if (shown) ids.push(errorId);
      if (ids.length) el.setAttribute("aria-describedby", ids.join(" "));
      else el.removeAttribute("aria-describedby");
    };

    const spokenText = (node) => {
      const copy = node.cloneNode(true);
      copy.querySelectorAll('[aria-hidden="true"]').forEach((n) => n.remove());
      copy.querySelectorAll('[role="img"][aria-label]').forEach((n) => {
        n.replaceWith(`${n.getAttribute("aria-label")}: `);
      });
      return copy.textContent.replace(/\s+/g, " ").trim();
    };

    const announceError = (el) => {
      const error = document.getElementById(el.dataset.error);
      if (!error) return;
      const label = el.labels?.[0] ? `${spokenText(el.labels[0])}: ` : "";
      clearTimeout(announceTimer);
      announcer.textContent = "";
      announcedField = el;
      announceTimer = setTimeout(() => {
        announcer.textContent = label + spokenText(error);
      }, 500);
    };

    const syncField = (el, { announce = false, forceShow = false } = {}) => {
      if (!el || !el.matches?.('input:not([type="radio"]):not([type="range"]), select, textarea')) return;

      let invalid = false;
      if (forceShow) {
        invalid = !el.validity.valid;
        el.classList.toggle("user-invalid-fallback", invalid);
      } else if (supportsUserInvalid) {
        invalid = el.matches(":user-invalid");
        if (!invalid) el.classList.remove("user-invalid-fallback");
      } else {
        const st = dirtyState.get(el);
        invalid = Boolean(st?.hasInteracted && st?.hasBlurred && !el.validity.valid);
        el.classList.toggle("user-invalid-fallback", invalid);
      }

      if (invalid) {
        if (announce && !announced.has(el)) {
          announceError(el);
          announced.add(el);
        }
        el.setAttribute("aria-invalid", "true");
        linkError(el, true);
        flagged.add(el);
      } else if (flagged.has(el) || el.getAttribute("aria-invalid") !== "true") {
        el.setAttribute("aria-invalid", "false");
        linkError(el, false);
        flagged.delete(el);
        announced.delete(el);
        if (announcedField === el) {
          clearTimeout(announceTimer);
          announcer.textContent = "";
        }
      }
    };

    const fields = () =>
      form.querySelectorAll('input:not([type="radio"]):not([type="range"]), select, textarea');

    fields().forEach((el) => el.setAttribute("aria-invalid", "false"));

    form.addEventListener(
      "blur",
      (e) => {
        const el = e.target;
        const st = dirtyState.get(el) || { hasInteracted: false, hasBlurred: false };
        st.hasBlurred = true;
        dirtyState.set(el, st);
        syncField(el, { announce: true });
      },
      true
    );

    form.addEventListener("input", (e) => {
      const el = e.target;
      const st = dirtyState.get(el) || { hasInteracted: false, hasBlurred: false };
      st.hasInteracted = true;
      dirtyState.set(el, st);
      if (el.getAttribute("aria-invalid") === "true" || !supportsUserInvalid) {
        syncField(el, { announce: false });
      }
    });

    form.addEventListener(
      "change",
      (e) => {
        const el = e.target;
        const st = dirtyState.get(el) || { hasInteracted: false, hasBlurred: false };
        st.hasInteracted = true;
        dirtyState.set(el, st);
        syncField(el, { announce: true });
      },
      true
    );

    form.addEventListener("reset", () => {
      setTimeout(() => {
        fields().forEach((el) => {
          dirtyState.delete(el);
          flagged.delete(el);
          announced.delete(el);
          el.classList.remove("user-invalid-fallback");
          el.setAttribute("aria-invalid", "false");
          linkError(el, false);
        });
        clearTimeout(announceTimer);
        announcer.textContent = "";
      });
    });

    return {
      syncAllOnSubmit: () => {
        fields().forEach((el) => {
          announced.add(el);
          syncField(el, { announce: false, forceShow: true });
        });
      },
    };
  }

  function allLikertSelected() {
    return LIKERT_QUESTIONS.every((q) => Boolean(feedbackForm.querySelector(`input[name="${q.key}"]:checked`)));
  }

  function syncLikertError(show) {
    const errEl = $("fb-likert-err");
    if (!errEl) return;
    errEl.hidden = !show;
    errEl.classList.toggle("is-shown", show);
  }

  function buildLikertControls() {
    const container = $("likert-rows");
    container.replaceChildren();
    for (const q of LIKERT_QUESTIONS) {
      const row = document.createElement("div");
      row.className = "likert-item";

      const labelWrap = document.createElement("div");
      labelWrap.className = "likert-label";
      const strong = document.createElement("strong");
      strong.textContent = q.title;
      const small = document.createElement("small");
      small.textContent = q.desc;
      labelWrap.append(strong, small);

      const pills = document.createElement("div");
      pills.className = "likert-pills";
      pills.setAttribute("role", "radiogroup");
      pills.setAttribute("aria-label", q.title);

      for (let score = 1; score <= 5; score++) {
        const lbl = document.createElement("label");
        lbl.className = "likert-pill";
        const radio = document.createElement("input");
        radio.type = "radio";
        radio.name = q.key;
        radio.value = String(score);
        radio.required = true;
        radio.addEventListener("change", () => {
          if (allLikertSelected()) syncLikertError(false);
        });
        const box = document.createElement("span");
        box.textContent = String(score);
        lbl.append(radio, box);
        pills.append(lbl);
      }

      row.append(labelWrap, pills);
      container.append(row);
    }
    syncLikertError(false);
  }

  const SHORT_MODEL_LABELS = {
    "base-id": "base-id · ID Fine-Tuned",
    base: "base · Multilingual",
    small: "small · Multilingual",
  };

  // ---- Init & Event Wiring ----
  async function loadConfig() {
    try {
      const res = await fetch("/api/config");
      const cfg = await res.json();
      state.config = cfg;
      state.selectedModel = cfg.default_model;
      state.rmsThreshold = cfg.rms_threshold;
      state.defaultFillers = cfg.default_fillers || [];
      state.fillerTerms = [...state.defaultFillers];

      modelSelect.replaceChildren();
      for (const m of cfg.available_models) {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = SHORT_MODEL_LABELS[m.id] || m.label;
        opt.title = m.label;
        if (m.id === cfg.default_model) opt.selected = true;
        modelSelect.append(opt);
      }

      setPracticeMode("Presentasi");
      updateThresholdMarker();
      updateFooter(cfg.active_model || cfg.default_model, cfg.active_backend);
      feedbackBadge.textContent = `${cfg.feedback_count}/${cfg.feedback_target_min}`;
    } catch (err) {
      showAlert(`Gagal memuat konfigurasi server lokal: ${err.message || err}`);
    }
  }

  function setPracticeMode(mode) {
    state.practiceMode = mode;
    document.querySelectorAll(".mode-btn").forEach((btn) => {
      const active = btn.dataset.mode === mode;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-checked", active ? "true" : "false");
    });
    promptModeLabel.textContent = mode === "Wawancara" ? "Pertanyaan Wawancara" : "Topik Presentasi";
    const list = state.config?.prompts?.[mode] || [];
    state.currentPrompt = list[0] || "";
    promptTextEl.textContent = state.currentPrompt ? `“${state.currentPrompt}”` : "-";
  }

  function cyclePrompt() {
    const list = state.config?.prompts?.[state.practiceMode] || [];
    if (list.length <= 1) return;
    const candidates = list.filter((p) => p !== state.currentPrompt);
    state.currentPrompt = candidates[Math.floor(Math.random() * candidates.length)];
    promptTextEl.textContent = `“${state.currentPrompt}”`;
  }

  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => setPracticeMode(btn.dataset.mode));
  });
  $("btn-cycle-prompt").addEventListener("click", cyclePrompt);

  modelSelect.addEventListener("change", () => {
    state.selectedModel = modelSelect.value;
    updateFooter(state.selectedModel, "siap dimuat saat mulai");
  });

  btnToggle.addEventListener("click", () => {
    if (state.isRecording) stopSession();
    else startSession();
  });
  btnReset.addEventListener("click", resetSession);
  btnSummary.addEventListener("click", () => openSummaryDialog(state.lastSummary));
  btnExportTxt.addEventListener("click", () => triggerDownload("txt"));
  btnExportJson.addEventListener("click", () => triggerDownload("json"));
  $("btn-sum-txt").addEventListener("click", () => triggerDownload("txt"));
  $("btn-sum-json").addEventListener("click", () => triggerDownload("json"));
  $("btn-sum-feedback").addEventListener("click", async () => {
    await closeTopLayer(summaryDialog);
    $("feedback-status").textContent = "";
    $("feedback-status").className = "feedback-status";
    feedbackDialog.showModal();
  });

  // Settings dialog
  const inputFillers = $("input-fillers");
  const inputRms = $("input-rms");
  const rmsDisplay = $("rms-value-display");

  btnSettings.addEventListener("click", () => {
    inputFillers.value = state.fillerTerms.join(", ");
    inputRms.value = String(state.rmsThreshold);
    rmsDisplay.textContent = state.rmsThreshold.toFixed(3);
    syncSliderVisual(inputRms);
    settingsDialog.showModal();
  });

  inputRms.addEventListener("input", () => {
    rmsDisplay.textContent = Number(inputRms.value).toFixed(3);
    syncSliderVisual(inputRms);
  });

  $("btn-restore-defaults").addEventListener("click", () => {
    inputFillers.value = state.defaultFillers.join(", ");
    const defRms = state.config?.rms_threshold ?? 0.016;
    inputRms.value = String(defRms);
    rmsDisplay.textContent = Number(defRms).toFixed(3);
    syncSliderVisual(inputRms);
  });

  $("btn-cancel-settings").addEventListener("click", () => closeTopLayer(settingsDialog));

  $("settings-form").addEventListener("submit", (e) => {
    e.preventDefault();
    state.fillerTerms = inputFillers.value
      .split(/[\n,]/)
      .map((s) => s.trim())
      .filter(Boolean);
    state.rmsThreshold = Number(inputRms.value);
    updateThresholdMarker();
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(
        JSON.stringify({
          type: "config",
          rms_threshold: state.rmsThreshold,
          filler_terms: state.fillerTerms,
        })
      );
    }
    closeTopLayer(settingsDialog);
  });

  // Feedback dialog (LO-3)
  const feedbackForm = $("feedback-form");
  const feedbackStatus = $("feedback-status");
  buildLikertControls();
  const feedbackValidator = initFormValidation(feedbackForm);

  btnFeedback.addEventListener("click", () => {
    feedbackStatus.textContent = "";
    feedbackStatus.className = "feedback-status";
    feedbackDialog.showModal();
  });

  $("btn-cancel-feedback").addEventListener("click", () => closeTopLayer(feedbackDialog));

  feedbackForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    feedbackValidator.syncAllOnSubmit();
    const likertOk = allLikertSelected();
    syncLikertError(!likertOk);

    if (!feedbackForm.checkValidity() || !likertOk) {
      const firstInvalid = feedbackForm.querySelector(":invalid");
      if (firstInvalid) firstInvalid.focus();
      feedbackStatus.textContent = "Lengkapi kolom wajib (*) dan pilih skor 1–5 untuk semua aspek.";
      feedbackStatus.className = "feedback-status err";
      return;
    }

    const fd = new FormData(feedbackForm);
    const payload = {
      major: String(fd.get("major") || "").trim(),
      semester: String(fd.get("semester") || "").trim(),
      environment: String(fd.get("environment") || "").trim(),
      ease_of_use: Number(fd.get("ease_of_use")),
      responsiveness: Number(fd.get("responsiveness")),
      transcription_quality: Number(fd.get("transcription_quality")),
      usefulness: Number(fd.get("usefulness")),
      overall_satisfaction: Number(fd.get("overall_satisfaction")),
      useful_features: String(fd.get("useful_features") || "").trim(),
      recognition_problems: String(fd.get("recognition_problems") || "").trim() || "-",
      latency_problems: String(fd.get("latency_problems") || "").trim() || "-",
      usability_issues: String(fd.get("usability_issues") || "").trim() || "-",
      missing_features_and_suggestions:
        String(fd.get("missing_features_and_suggestions") || "").trim() || "-",
    };

    const submitBtn = $("btn-submit-feedback");
    submitBtn.disabled = true;
    feedbackStatus.textContent = "Menyimpan penilaian…";
    feedbackStatus.className = "feedback-status";

    try {
      const res = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      feedbackBadge.textContent = `${data.total_responses}/${data.target_min}`;
      feedbackStatus.textContent =
        `Terima kasih! Penilaian tersimpan sebagai partisipan ${data.user_id} (total ${data.total_responses}/${data.target_min}).`;
      feedbackStatus.className = "feedback-status ok";
      feedbackForm.reset();
      buildLikertControls();
    } catch (err) {
      feedbackStatus.textContent = `Gagal menyimpan penilaian: ${err.message || err}`;
      feedbackStatus.className = "feedback-status err";
    } finally {
      submitBtn.disabled = false;
    }
  });

  // Boot
  initDialogs();
  syncSliderVisual(inputRms);
  loadConfig();
})();
