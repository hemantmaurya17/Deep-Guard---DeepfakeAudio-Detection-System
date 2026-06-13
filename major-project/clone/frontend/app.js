/* =========================================
   Voice Clone Studio — app.js
   FastAPI Backend: http://localhost:8002
   Model: Coqui XTTS v2
   ========================================= */

const API = "http://localhost:8002";
let outputBlob       = null;
let progressInterval = null;
let mediaRecorder    = null;
let recordedChunks   = [];
let recTimer         = null;
let recSeconds       = 0;

// Multiple reference audios support (max 5)
let referenceFiles   = []; // Array of File objects
let activeSource     = null; // "file" or "mic"

// ── Init ──
document.addEventListener("DOMContentLoaded", () => {
  checkApi();
  document.getElementById("clone-text").addEventListener("input", () => {
    document.getElementById("char-count").textContent =
      document.getElementById("clone-text").value.length;
  });
});

// ── API Health Check ──
async function checkApi() {
  const pill = document.getElementById("api-status");
  try {
    const r = await fetch(`${API}/health`, { signal: AbortSignal.timeout(3000) });
    if (r.ok) {
      pill.textContent = "● API Connected";
      pill.classList.add("connected");
    } else throw new Error();
  } catch {
    pill.textContent = "● API Offline";
  }
}

// ── Drag & Drop ──
function onDragOver(event, zoneId) {
  event.preventDefault();
  document.getElementById(zoneId).classList.add("over");
}
function onDragLeave(zoneId) {
  document.getElementById(zoneId).classList.remove("over");
}
function onDrop(event) {
  event.preventDefault();
  document.getElementById("speaker-drop").classList.remove("over");
  const files = Array.from(event.dataTransfer.files).filter(f => f.type.startsWith("audio/"));
  if (files.length === 0) { showToast("⚠ Please drop valid audio files."); return; }
  addReferenceFiles(files);
}

// ── File Select ──
function onFileSelect(event) {
  const files = Array.from(event.target.files);
  if (files.length > 0) addReferenceFiles(files);
}

// ── Add Reference Files (max 5) ──
function addReferenceFiles(newFiles) {
  activeSource   = "file";
  recordedChunks = [];

  for (const file of newFiles) {
    if (referenceFiles.length >= 5) {
      showToast("⚠ Maximum 5 reference audios allowed.");
      break;
    }
    // Duplicate check
    if (!referenceFiles.find(f => f.name === file.name && f.size === file.size)) {
      referenceFiles.push(file);
    }
  }

  renderReferenceList();
  showToast(`✓ ${referenceFiles.length} reference audio(s) loaded.`);
}

// ── Render Reference File List ──
function renderReferenceList() {
  const preview = document.getElementById("speaker-preview");
  const list    = document.getElementById("speaker-fname");

  if (referenceFiles.length === 0) {
    preview.classList.add("hidden");
    return;
  }

  preview.classList.remove("hidden");

  // File list HTML banao
  let html = `<div style="display:flex;flex-direction:column;gap:8px;margin-bottom:10px;">`;
  referenceFiles.forEach((file, idx) => {
    html += `
      <div style="display:flex;align-items:center;gap:8px;padding:6px 10px;background:var(--color-background-secondary);border-radius:6px;border:1px solid var(--color-border-tertiary);">
        <span style="font-size:12px;color:var(--color-text-secondary);min-width:20px;">${idx + 1}.</span>
        <span style="font-size:13px;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${file.name}</span>
        <audio src="${URL.createObjectURL(file)}" controls style="height:28px;width:160px;"></audio>
        <button onclick="removeReference(${idx})" style="background:none;border:none;cursor:pointer;color:var(--color-text-secondary);font-size:16px;padding:0 4px;" title="Remove">✕</button>
      </div>`;
  });
  html += `</div>`;
  html += `<div style="font-size:12px;color:var(--color-text-tertiary);">${referenceFiles.length}/5 reference audios — ${5 - referenceFiles.length} more add kar sakte ho</div>`;

  list.innerHTML = html;
  drawWaveform("speaker-wave");
}

// ── Remove a Reference File ──
function removeReference(idx) {
  referenceFiles.splice(idx, 1);
  if (referenceFiles.length === 0) activeSource = null;
  renderReferenceList();
  showToast("✓ Reference audio removed.");
}

// ── Microphone Recording ──
async function toggleRecord() {
  const btn = document.getElementById("rec-btn");
  const bar = document.getElementById("rec-bar");

  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
    clearInterval(recTimer);
    btn.innerHTML = micIcon() + " Start Recording";
    bar.classList.add("hidden");
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });

    activeSource   = "mic";
    referenceFiles = [];
    recordedChunks = [];
    document.getElementById("speaker-file").value = "";
    renderReferenceList();

    mediaRecorder = new MediaRecorder(stream);
    mediaRecorder.ondataavailable = e => { if (e.data.size > 0) recordedChunks.push(e.data); };

    mediaRecorder.onstop = () => {
      const blob = new Blob(recordedChunks, { type: "audio/wav" });
      const file = new File([blob], "recorded_voice.wav", { type: "audio/wav" });
      referenceFiles = [file];
      renderReferenceList();
      showToast("✓ Microphone recording ready!");
      stream.getTracks().forEach(t => t.stop());
    };

    mediaRecorder.start();
    recSeconds = 0;
    bar.classList.remove("hidden");
    document.getElementById("rec-time").textContent = "0s";

    recTimer = setInterval(() => {
      recSeconds++;
      document.getElementById("rec-time").textContent = recSeconds + "s";
      if (recSeconds >= 30) {
        mediaRecorder.stop();
        clearInterval(recTimer);
        btn.innerHTML = micIcon() + " Start Recording";
        bar.classList.add("hidden");
        showToast("⏹ Recording stopped — 30s max reached.");
      }
    }, 1000);

    btn.innerHTML = stopIcon() + " Stop Recording";

  } catch (err) {
    showToast("⚠ Microphone access denied.");
  }
}

function micIcon() {
  return `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
    <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3z"/>
    <path d="M19 10v2a7 7 0 0 1-14 0v-2"/>
    <line x1="12" y1="19" x2="12" y2="22"/>
  </svg>`;
}
function stopIcon() {
  return `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
    <rect x="6" y="6" width="12" height="12" rx="2"/>
  </svg>`;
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
    pct = Math.min(pct + Math.random() * 8, 88);
    document.getElementById("progress-fill").style.width = pct + "%";
    const idx = Math.min(Math.floor(pct / 25), steps.length - 1);
    document.getElementById("progress-label").textContent = steps[idx];
  }, 350);
}
function finishProgress() {
  clearInterval(progressInterval);
  document.getElementById("progress-fill").style.width = "100%";
  setTimeout(() => document.getElementById("progress").classList.add("hidden"), 700);
}

// ── Clone Voice ──
async function cloneVoice() {
  const text = document.getElementById("clone-text").value.trim();

  if (!text) { showToast("⚠ Please enter text to synthesize."); return; }
  if (referenceFiles.length === 0) { showToast("⚠ Please upload or record at least one reference audio."); return; }

  const btn = document.getElementById("clone-btn");
  btn.disabled = true;
  btn.innerHTML = `<div class="spinner"></div> Cloning Voice...`;
  showProgress("Loading XTTS v2...");

  try {
    const body = new FormData();

    // Saari reference files attach karo
    referenceFiles.forEach(file => {
      body.append("speaker_audio", file);
    });

    body.append("text",        text);
    body.append("language",    document.getElementById("clone-lang").value);
    body.append("speed",       document.getElementById("speed").value);
    body.append("temperature", document.getElementById("temperature").value);

    animateProgress([
      "Loading XTTS v2...",
      "Extracting speaker embedding...",
      "Generating speech tokens...",
      "Running HiFi-GAN vocoder..."
    ]);

    const res = await fetch(`${API}/api/clone`, { method: "POST", body });

    if (!res.ok) {
      let detail = `Server error ${res.status}`;
      try {
        const errJson = await res.json();
        if (errJson.detail) detail = errJson.detail;
      } catch {}
      throw new Error(detail);
    }

    outputBlob = await res.blob();
    finishProgress();

    document.getElementById("output-audio").src = URL.createObjectURL(outputBlob);
    document.getElementById("result-box").classList.remove("hidden");
    drawWaveform("output-wave");
    showToast("✓ Voice cloned successfully!");

  } catch (err) {
    finishProgress();
    showToast("⚠ " + err.message);
  } finally {
    btn.disabled = false;
    btn.innerHTML = `
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
        <polygon points="5 3 19 12 5 21 5 3"/>
      </svg>
      Clone &amp; Generate Voice`;
  }
}

// ── Download ──
function downloadResult() {
  if (!outputBlob) { showToast("ℹ No output to download."); return; }
  const a    = document.createElement("a");
  a.href     = URL.createObjectURL(outputBlob);
  a.download = "cloned_voice.wav";
  a.click();
}

// ── Send to Deepfake Detector ──
function sendToDetect() {
  if (!outputBlob) { showToast("ℹ No output to send."); return; }
  const reader = new FileReader();
  reader.onload = () => {
    sessionStorage.setItem("deepfake_audio_b64",  reader.result);
    sessionStorage.setItem("deepfake_audio_name", "cloned_voice.wav");
    window.location.href = "../../deepfake/frontend/index.html";
  };
  reader.readAsDataURL(outputBlob);
}

// ── Reset ──
function resetAll() {
  document.getElementById("clone-text").value               = "";
  document.getElementById("char-count").textContent         = "0";
  document.getElementById("speaker-file").value             = "";
  document.getElementById("speaker-preview").classList.add("hidden");
  document.getElementById("result-box").classList.add("hidden");
  document.getElementById("speaker-player").src             = "";
  document.getElementById("output-audio").src               = "";
  outputBlob     = null;
  recordedChunks = [];
  mediaRecorder  = null;
  activeSource   = null;
  referenceFiles = [];
  document.getElementById("speaker-fname").innerHTML = "";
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