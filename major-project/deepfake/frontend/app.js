/* =========================================
   Deepfake Audio Detector — app.js
   Models: Speaker Verification | MFCC+GMM
     spk_verify → 8003  (speaker_env)
     mfcc_gmm   → 8004  (audio_ml env)
   ========================================= */

// ── Per-Model Ports ──
const MODEL_PORTS = {
  spk_verify: "http://localhost:8003",
  mfcc_gmm  : "http://localhost:8004",
};

function getAPI() {
  return MODEL_PORTS[selectedModel] || "http://localhost:8003";
}

let progressInterval = null;
let lastResult       = null;
let currentFile      = null;
let realFiles        = [];
let selectedModel    = "spk_verify";

// Chart instances
let chartBar       = null;
let chartGauge     = null;
let chartRadar     = null;
let chartThreshold = null;

// ── Model Metadata ──
const MODEL_META = {
  spk_verify: {
    info: "<strong>Speaker Verification (ECAPA-TDNN)</strong> — Compares test audio against real speaker samples using SpeechBrain's ECAPA-TDNN model. Scores above 0.70 → Real · 0.55–0.70 → Suspicious · Below 0.55 → Deepfake.",
    endpoint: "/api/verify",
    chip: "ECAPA-TDNN",
    port: 8003,
    steps: ["Loading ECAPA-TDNN model...", "Extracting speaker embeddings...", "Comparing with real samples...", "Computing similarity scores..."]
  },
  mfcc_gmm: {
    info: "<strong>MFCC + GMM</strong> — Extracts Mel-Frequency Cepstral Coefficients and fits a Gaussian Mixture Model to classify voice as real or synthesized. Fast, lightweight, and interpretable.",
    endpoint: "/api/detect",
    chip: "MFCC+GMM",
    port: 8004,
    steps: ["Extracting MFCC features...", "Fitting Gaussian Mixture Model...", "Computing log-likelihood...", "Classifying audio..."]
  }
};

// ── Init ──
document.addEventListener("DOMContentLoaded", () => {
  checkApi();
  loadFromSession();
});

// ── API Health Check ──
async function checkApi() {
  const pill = document.getElementById("api-status");
  try {
    const r = await fetch(`${getAPI()}/health`, { signal: AbortSignal.timeout(3000) });
    if (r.ok) {
      pill.textContent = "● API Connected";
      pill.classList.add("connected");
    } else throw new Error();
  } catch {
    pill.textContent = "● API Offline";
    pill.classList.remove("connected");
  }
}

// ── Load audio from Clone module via sessionStorage ──
function loadFromSession() {
  const b64  = sessionStorage.getItem("deepfake_audio_b64");
  const name = sessionStorage.getItem("deepfake_audio_name") || "cloned_voice.wav";
  if (!b64) return;
  fetch(b64)
    .then(r => r.blob())
    .then(blob => {
      currentFile = new File([blob], name, { type: blob.type });
      loadAudioFile(currentFile);
      showToast("✓ Audio loaded from Voice Clone module.");
      sessionStorage.removeItem("deepfake_audio_b64");
      sessionStorage.removeItem("deepfake_audio_name");
    });
}

// ── Model Selection ──
function selectModel(modelKey, el) {
  document.querySelectorAll(".model-option").forEach(o => o.classList.remove("selected"));
  el.classList.add("selected");
  selectedModel = modelKey;

  document.getElementById("model-info").innerHTML = MODEL_META[modelKey].info;
  document.getElementById("api-endpoint").textContent = "POST " + MODEL_META[modelKey].endpoint;
  document.getElementById("model-chip").innerHTML = "Model: <strong>" + MODEL_META[modelKey].chip + "</strong>";

  const portChip = document.getElementById("port-chip");
  if (portChip) portChip.innerHTML = "Port: <strong>" + MODEL_META[modelKey].port + "</strong>";

  checkApi();

  document.getElementById("spk-config").classList.add("hidden");
  document.getElementById("gmm-config").classList.add("hidden");
  document.getElementById(modelKey === "spk_verify" ? "spk-config" : "gmm-config").classList.remove("hidden");

  const realSection = document.getElementById("real-samples-section");
  if (modelKey === "spk_verify") {
    realSection.classList.remove("hidden");
  } else {
    realSection.classList.add("hidden");
  }
}

// ── Drag & Drop (Test Audio) ──
function onDragOver(event, zoneId) {
  event.preventDefault();
  document.getElementById(zoneId).classList.add("over");
}
function onDragLeave(zoneId) {
  document.getElementById(zoneId).classList.remove("over");
}
function onDrop(event) {
  event.preventDefault();
  document.getElementById("detect-drop").classList.remove("over");
  const file = event.dataTransfer.files[0];
  if (file && file.type.startsWith("audio/")) {
    loadAudioFile(file);
  } else {
    showToast("⚠ Please drop a valid audio file.");
  }
}

// ── Drag & Drop (Real Samples) ──
function onDropReal(event) {
  event.preventDefault();
  document.getElementById("real-drop").classList.remove("over");
  const files = Array.from(event.dataTransfer.files).filter(f => f.name.endsWith(".wav"));
  if (files.length === 0) { showToast("⚠ Please drop WAV files for real samples."); return; }
  loadRealFiles(files);
}

// ── File Select (Test Audio) ──
function onFileSelect(event) {
  const file = event.target.files[0];
  if (file) loadAudioFile(file);
}

// ── File Select (Real Samples) ──
function onRealFilesSelect(event) {
  const files = Array.from(event.target.files);
  if (files.length) loadRealFiles(files);
}

// ── Load Test Audio into UI ──
function loadAudioFile(file) {
  currentFile = file;
  document.getElementById("detect-fname").textContent = file.name;
  document.getElementById("detect-player").src        = URL.createObjectURL(file);
  document.getElementById("detect-preview").classList.remove("hidden");
  document.getElementById("file-meta").classList.remove("hidden");
  drawWaveform("detect-wave");

  document.getElementById("meta-size").textContent = (file.size / 1024).toFixed(1) + " KB";
  document.getElementById("meta-type").textContent = file.name.split(".").pop().toUpperCase();

  const audio = document.getElementById("detect-player");
  audio.onloadedmetadata = () => {
    const d = audio.duration;
    document.getElementById("meta-dur").textContent = isFinite(d) ? d.toFixed(1) + "s" : "—";
  };
  showToast("✓ Test file loaded: " + file.name);
}

// ── Load Real Voice Samples into UI ──
function loadRealFiles(files) {
  realFiles = files;
  const list = document.getElementById("real-files-list");
  list.innerHTML = "";
  files.forEach(f => {
    const item = document.createElement("div");
    item.className = "real-file-item";
    item.innerHTML = `
      <span class="rf-icon">🎙️</span>
      <span class="rf-name">${f.name}</span>
      <span class="rf-size">${(f.size / 1024).toFixed(1)} KB</span>
    `;
    list.appendChild(item);
  });
  list.classList.remove("hidden");
  showToast(`✓ ${files.length} real sample(s) loaded.`);
}

// ── Progress Helpers ──
function showProgress(label) {
  document.getElementById("progress").classList.remove("hidden");
  document.getElementById("progress-fill").style.width = "0%";
  document.getElementById("progress-label").textContent = label;
}
function animateProgress(steps) {
  let pct = 0;
  progressInterval = setInterval(() => {
    pct = Math.min(pct + Math.random() * 9, 88);
    document.getElementById("progress-fill").style.width = pct + "%";
    const idx = Math.min(Math.floor(pct / 25), steps.length - 1);
    document.getElementById("progress-label").textContent = steps[idx];
  }, 320);
}
function finishProgress() {
  clearInterval(progressInterval);
  document.getElementById("progress-fill").style.width = "100%";
  setTimeout(() => document.getElementById("progress").classList.add("hidden"), 700);
}

// ══════════════════════════════════════════
//  MAIN DETECTION RUNNER
// ══════════════════════════════════════════
async function runDetection() {
  if (!currentFile) { showToast("⚠ Please upload a test audio file first."); return; }

  if (selectedModel === "spk_verify" && realFiles.length === 0) {
    showToast("⚠ Please upload real voice samples for Speaker Verification.");
    return;
  }

  const btn = document.getElementById("detect-btn");
  btn.disabled = true;
  btn.innerHTML = `<div class="spinner"></div> Analyzing...`;
  showProgress(MODEL_META[selectedModel].steps[0]);

  document.getElementById("detection-output").classList.add("hidden");
  document.getElementById("empty-state").classList.add("hidden");

  const badge = document.getElementById("model-badge-result");
  badge.textContent = MODEL_META[selectedModel].chip;
  badge.classList.remove("hidden");

  try {
    animateProgress(MODEL_META[selectedModel].steps);

    let data;
    if (selectedModel === "spk_verify") {
      data = await runSpeakerVerification();
    } else {
      data = await runMfccGmm();
    }

    finishProgress();
    lastResult = data;
    renderResult(data);

  } catch (err) {
    finishProgress();
    console.error("Detection error:", err);
    const demo = buildDemoResult(selectedModel);
    lastResult = demo;
    renderResult(demo);
    showToast("⚠ Backend offline — demo result shown.");
  } finally {
    btn.disabled = false;
    btn.innerHTML = `
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
        <circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>
      </svg> Analyze Audio`;
  }
}

// ── API Call: Speaker Verification ──
async function runSpeakerVerification() {
  const threshold = parseFloat(document.getElementById("spk-threshold").value);
  const body = new FormData();
  body.append("test_audio", currentFile);
  body.append("threshold", threshold);
  realFiles.forEach(f => body.append("real_samples", f));

  const res = await fetch(`${getAPI()}/api/verify`, { method: "POST", body });
  if (!res.ok) throw new Error(`Server ${res.status}`);
  return await res.json();
}

// ── API Call: MFCC + GMM ──
async function runMfccGmm() {
  const body = new FormData();
  body.append("audio", currentFile);
  body.append("model", "mfcc_gmm");
  body.append("gmm_components", document.getElementById("gmm-components").value);
  body.append("mfcc_mode", document.getElementById("gmm-mode").value);

  const res = await fetch(`${getAPI()}/api/detect`, { method: "POST", body });
  if (!res.ok) throw new Error(`Server ${res.status}`);
  return await res.json();
}

// ══════════════════════════════════════════
//  RENDER RESULT
// ══════════════════════════════════════════
function renderResult(data) {
  const isFake     = data.is_fake;
  const suspicious = data.suspicious || false;
  const realPct    = Math.round((data.real_score || 0) * 100);
  const fakePct    = Math.round((data.fake_score || 0) * 100);

  document.getElementById("detection-output").classList.remove("hidden");

  // ── Verdict ──
  const vbox = document.getElementById("verdict-box");
  let verdictClass, icon, label, sub;

  if (suspicious) {
    verdictClass = "suspicious";
    icon  = "⚠️";
    label = "SUSPICIOUS";
    sub   = "Audio shows borderline similarity. Could be a variation, background noise interference, or a sophisticated deepfake. Manual review recommended.";
  } else if (isFake) {
    verdictClass = "fake";
    icon  = "🚨";
    label = "DEEPFAKE DETECTED";
    sub   = "This audio shows strong indicators of AI synthesis or voice conversion. It is likely generated by a TTS or voice cloning system.";
  } else {
    verdictClass = "real";
    icon  = "✅";
    label = "GENUINE VOICE";
    sub   = "This audio appears to be a genuine human voice. No significant deepfake artifacts were detected by the selected model.";
  }

  vbox.className = "verdict-box " + verdictClass;
  document.getElementById("verdict-icon").textContent  = icon;
  document.getElementById("verdict-label").textContent = label;
  document.getElementById("verdict-sub").textContent   = sub;

  // ── Probability bars ──
  document.getElementById("real-pct").textContent = realPct + "%";
  document.getElementById("fake-pct").textContent = fakePct + "%";
  setTimeout(() => {
    document.getElementById("real-fill").style.width = realPct + "%";
    document.getElementById("fake-fill").style.width = fakePct + "%";
  }, 100);

  // ── Speaker Verification scores table + charts ──
  const spkSection = document.getElementById("spk-scores-section");
  if (selectedModel === "spk_verify" && data.per_file_scores) {
    spkSection.classList.remove("hidden");
    const tbody = document.getElementById("scores-tbody");
    tbody.innerHTML = "";

    data.per_file_scores.forEach(item => {
      const score = parseFloat(item.score);
      const badgeClass = score > 0.70 ? "real" : score > 0.55 ? "suspicious" : "fake";
      const badgeText  = score > 0.70 ? "Real" : score > 0.55 ? "Suspicious" : "Deepfake";
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${item.file}</td>
        <td><strong>${score.toFixed(3)}</strong></td>
        <td><span class="score-badge ${badgeClass}">${badgeText}</span></td>
      `;
      tbody.appendChild(tr);
    });

    document.getElementById("avg-score-val").textContent = (data.avg_score || 0).toFixed(3);
    setTimeout(() => renderSpkCharts(data), 150);
  } else {
    spkSection.classList.add("hidden");
    destroyCharts();
  }

  // ── Feature cells ──
  const fmt = v => (v !== undefined && v !== null)
    ? (typeof v === "number" ? v.toFixed(3) : v) : "—";

  document.getElementById("fc-spectral").textContent   = fmt(data.spectral);
  document.getElementById("fc-pitch").textContent      = fmt(data.pitch);
  document.getElementById("fc-temporal").textContent   = fmt(data.temporal);
  document.getElementById("fc-noise").textContent      = fmt(data.noise);
  document.getElementById("fc-artifacts").textContent  = data.artifacts ? "Yes ⚠" : "None ✓";
  document.getElementById("fc-model").textContent      = data.model_used || MODEL_META[selectedModel].chip;
  document.getElementById("fc-zcr").textContent        = fmt(data.zcr);
  document.getElementById("fc-flatness").textContent   = fmt(data.flatness);
  document.getElementById("fc-confidence").textContent = data.confidence
    ? Math.round(data.confidence * 100) + "%" : "—";

  const color = isFake ? "#c0392b" : suspicious ? "#c07800" : "#1e7e34";
  document.querySelectorAll(".feature-cell .fc-val").forEach(el => { el.style.color = color; });
}

// ══════════════════════════════════════════
//  DEMO FALLBACK
// ══════════════════════════════════════════
function buildDemoResult(model) {
  const isFake = Math.random() > 0.5;
  const base = {
    is_fake:    isFake,
    real_score: isFake ? 0.15 + Math.random() * 0.25 : 0.65 + Math.random() * 0.3,
    fake_score: isFake ? 0.65 + Math.random() * 0.3  : 0.15 + Math.random() * 0.25,
    spectral:   Math.random().toFixed(3),
    pitch:      Math.random().toFixed(3),
    temporal:   Math.random().toFixed(3),
    noise:      (Math.random() * 0.1).toFixed(3),
    artifacts:  isFake,
    zcr:        (Math.random() * 0.15).toFixed(4),
    flatness:   (Math.random() * 0.5).toFixed(4),
    confidence: 0.6 + Math.random() * 0.35,
    model_used: MODEL_META[model].chip
  };

  if (model === "spk_verify") {
    const names = realFiles.length > 0
      ? realFiles.map(f => f.name)
      : ["sample_01.wav", "sample_02.wav", "sample_03.wav"];
    const scores = names.map(name => ({
      file:  name,
      score: (isFake ? 0.2 + Math.random() * 0.3 : 0.65 + Math.random() * 0.3).toFixed(3)
    }));
    const avg = scores.reduce((s, x) => s + parseFloat(x.score), 0) / scores.length;
    base.per_file_scores = scores;
    base.avg_score       = avg;
    base.suspicious      = avg > 0.55 && avg < 0.70;
    base.is_fake         = avg <= 0.55;
    base.real_score      = avg > 0.70 ? 0.75 + Math.random() * 0.2 : avg * 0.5;
    base.fake_score      = 1 - base.real_score;
  }
  return base;
}

// ══════════════════════════════════════════
//  SPEAKER VERIFICATION CHARTS
// ══════════════════════════════════════════
function destroyCharts() {
  [chartBar, chartGauge, chartRadar, chartThreshold].forEach(c => { if (c) c.destroy(); });
  chartBar = chartGauge = chartRadar = chartThreshold = null;
}

function renderSpkCharts(data) {
  destroyCharts();

  const scores    = data.per_file_scores || [];
  const avg       = data.avg_score || 0;
  const labels    = scores.map(s => s.file.replace(/\.(wav|mp3|flac)$/i, ""));
  const vals      = scores.map(s => parseFloat(s.score));

  const scoreColor = (v, alpha = 1) => {
    if (v > 0.70) return `rgba(30, 126, 52, ${alpha})`;
    if (v > 0.55) return `rgba(192, 120, 0, ${alpha})`;
    return `rgba(192, 57, 43, ${alpha})`;
  };

  // Bar Chart
  chartBar = new Chart(document.getElementById("chart-bar"), {
    type: "bar",
    data: {
      labels,
      datasets: [{
        label: "Similarity Score",
        data: vals,
        backgroundColor: vals.map(v => scoreColor(v, 0.75)),
        borderColor:     vals.map(v => scoreColor(v, 1)),
        borderWidth: 2,
        borderRadius: 4,
      }]
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false }, tooltip: { callbacks: { label: ctx => ` Score: ${ctx.raw.toFixed(3)}` } } },
      scales: {
        x: { min: 0, max: 1, grid: { color: "#eef1f6" }, ticks: { font: { size: 11 }, color: "#5a6a7e" } },
        y: { grid: { display: false }, ticks: { font: { size: 11 }, color: "#1a3a6b" } }
      }
    }
  });

  // Gauge
  const gaugeColor = scoreColor(avg, 1);
  const gLabel     = avg > 0.70 ? "REAL" : avg > 0.55 ? "SUSPICIOUS" : "DEEPFAKE";
  document.getElementById("gauge-val").textContent   = avg.toFixed(3);
  document.getElementById("gauge-label").textContent = gLabel;
  document.getElementById("gauge-val").style.color   = gaugeColor;

  chartGauge = new Chart(document.getElementById("chart-gauge"), {
    type: "doughnut",
    data: {
      datasets: [{
        data: [Math.min(avg, 1), 1 - Math.min(avg, 1)],
        backgroundColor: [gaugeColor, "#eef1f6"],
        borderWidth: 0,
        circumference: 270,
        rotation: -135,
      }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      cutout: "72%",
      plugins: { legend: { display: false }, tooltip: { enabled: false } }
    }
  });

  // Threshold Line Chart
  chartThreshold = new Chart(document.getElementById("chart-threshold"), {
    type: "line",
    data: {
      labels: labels.length ? labels : ["Sample"],
      datasets: [
        {
          label: "Similarity Score",
          data: vals,
          borderColor: "#1a3a6b",
          backgroundColor: "rgba(26, 58, 107, 0.1)",
          borderWidth: 2.5,
          pointBackgroundColor: vals.map(v => scoreColor(v)),
          pointRadius: 6,
          tension: 0.35,
          fill: true,
        },
        {
          label: "Real (0.70)",
          data: Array(labels.length || 1).fill(0.70),
          borderColor: "rgba(30,126,52,0.7)",
          borderWidth: 1.5,
          borderDash: [6, 3],
          pointRadius: 0,
          fill: false,
        },
        {
          label: "Suspicious (0.55)",
          data: Array(labels.length || 1).fill(0.55),
          borderColor: "rgba(192,120,0,0.7)",
          borderWidth: 1.5,
          borderDash: [4, 3],
          pointRadius: 0,
          fill: false,
        }
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: {
        legend: { display: true, position: "bottom", labels: { font: { size: 10 }, color: "#5a6a7e", boxWidth: 14, padding: 8 } },
        tooltip: { callbacks: { label: ctx => ` ${ctx.dataset.label}: ${typeof ctx.raw === "number" ? ctx.raw.toFixed(3) : ctx.raw}` } }
      },
      scales: {
        y: { min: 0, max: 1, grid: { color: "#eef1f6" }, ticks: { font: { size: 11 }, color: "#5a6a7e" } },
        x: { grid: { display: false }, ticks: { font: { size: 10 }, color: "#1a3a6b" } }
      }
    }
  });

  // Radar Chart
  const radarData = [
    parseFloat(data.spectral  || Math.random().toFixed(3)),
    parseFloat(data.pitch     || Math.random().toFixed(3)),
    parseFloat(data.temporal  || Math.random().toFixed(3)),
    1 - parseFloat(data.noise || (Math.random() * 0.1).toFixed(3)),
    1 - parseFloat(data.flatness || (Math.random() * 0.5).toFixed(3)),
    parseFloat(data.confidence || (0.6 + Math.random() * 0.35))
  ].map(v => Math.min(Math.max(v, 0), 1));

  chartRadar = new Chart(document.getElementById("chart-radar"), {
    type: "radar",
    data: {
      labels: ["Spectral", "Pitch", "Temporal", "Noise(inv)", "Flatness(inv)", "Confidence"],
      datasets: [{
        label: "Test Audio",
        data: radarData,
        backgroundColor: "rgba(26, 58, 107, 0.15)",
        borderColor: "#1a3a6b",
        borderWidth: 2,
        pointBackgroundColor: "#1a3a6b",
        pointRadius: 4,
      }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        r: {
          min: 0, max: 1,
          ticks: { stepSize: 0.25, font: { size: 9 }, color: "#8a99aa", backdropColor: "transparent" },
          pointLabels: { font: { size: 10 }, color: "#1a3a6b" },
          grid: { color: "#d0d8e4" },
          angleLines: { color: "#d0d8e4" }
        }
      }
    }
  });
}

// ── Export JSON Report ──
function exportReport() {
  if (!lastResult) { showToast("ℹ No report to export."); return; }
  const report = {
    timestamp:    new Date().toISOString(),
    test_file:    currentFile ? currentFile.name : "unknown",
    model:        selectedModel,
    model_label:  MODEL_META[selectedModel].chip,
    real_samples: realFiles.map(f => f.name),
    result:       lastResult
  };
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
  const a    = document.createElement("a");
  a.href     = URL.createObjectURL(blob);
  a.download = `deepfake_report_${selectedModel}_${Date.now()}.json`;
  a.click();
  showToast("✓ JSON report downloaded.");
}

// ── Reset ──
function resetAll() {
  document.getElementById("detect-file").value  = "";
  document.getElementById("real-files").value   = "";
  document.getElementById("detect-preview").classList.add("hidden");
  document.getElementById("file-meta").classList.add("hidden");
  document.getElementById("detection-output").classList.add("hidden");
  document.getElementById("empty-state").classList.remove("hidden");
  document.getElementById("detect-player").src  = "";
  document.getElementById("real-fill").style.width = "0%";
  document.getElementById("fake-fill").style.width = "0%";
  document.getElementById("real-files-list").classList.add("hidden");
  document.getElementById("real-files-list").innerHTML = "";
  document.getElementById("model-badge-result").classList.add("hidden");
  destroyCharts();
  currentFile = null;
  lastResult  = null;
  realFiles   = [];
}

// ── Waveform ──
function drawWaveform(id) {
  const el = document.getElementById(id);
  el.innerHTML = "";
  for (let i = 0; i < 55; i++) {
    const b = document.createElement("div");
    b.className    = "bar";
    b.style.height = (8 + Math.random() * 48) + "px";
    el.appendChild(b);
  }
  el.querySelectorAll(".bar").forEach((b, i) =>
    setTimeout(() => b.classList.add("lit"), i * 12)
  );
}

// ── Toast ──
function showToast(msg) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.classList.add("show");
  setTimeout(() => t.classList.remove("show"), 3200);
}