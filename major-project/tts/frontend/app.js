/* =========================================
   TTS Studio — app.js
   ParrotTTS: http://localhost:8000
   MahaTTS:   http://localhost:8001
   ========================================= */

const API_PARROT = "http://localhost:8000";
const API_MAHA   = "http://localhost:8001";

let currentEngine = "maha";
let outputBlob    = null;
let progressInterval = null;

const ENGINE_INFO = {
  maha:   "<strong>MahaTTS</strong> — Open-source multilingual Indian TTS. Best for Hindi, Marathi, Bengali, Telugu, Tamil and other Indian languages.",
  parrot: "<strong>ParrotTTS</strong> — Neural TTS with HuBERT + HiFi-GAN. Supports Hindi, English, Gujarati, Kannada and Bhojpuri."
};

const ENGINE_SPEAKERS = {
  maha: `
    <option value="female_1">Female — Priya</option>
    <option value="female_2">Female — Ananya</option>
    <option value="male_1">Male — Arjun</option>
    <option value="male_2">Male — Rahul</option>
    <option value="neutral">Neutral</option>`,
  parrot: `
    <option value="hi_f">Hindi — Female</option>
    <option value="hi_m">Hindi — Male</option>
    <option value="en_f">English — Female</option>
    <option value="en_m">English — Male</option>
    <option value="gu_f">Gujarati — Female</option>
    <option value="gu_m">Gujarati — Male</option>
    <option value="kn_f">Kannada — Female</option>
    <option value="kn_m">Kannada — Male</option>
    <option value="bho_f">Bhojpuri — Female</option>
    <option value="bho_m">Bhojpuri — Male</option>`
};

// Engine ke hisaab se language options
const ENGINE_LANGUAGES = {
  maha: `
    <option value="hi">Hindi — हिंदी</option>
    <option value="en">English</option>
    <option value="mr">Marathi — मराठी</option>
    <option value="bn">Bengali — বাংলা</option>
    <option value="te">Telugu — తెలుగు</option>
    <option value="ta">Tamil — தமிழ்</option>
    <option value="gu">Gujarati — ગુજરાતી</option>
    <option value="kn">Kannada — ಕನ್ನಡ</option>`,
  parrot: `
    <option value="hi">Hindi</option>
    <option value="en">English</option>
    <option value="gu">Gujarati</option>
    <option value="kn">Kannada</option>
    <option value="bho">Bhojpuri</option>`
};

// ── Init ──
document.addEventListener("DOMContentLoaded", () => {
  checkApi();
  document.getElementById("tts-text").addEventListener("input", () => {
    document.getElementById("char-count").textContent =
      document.getElementById("tts-text").value.length;
  });
});

// ── API Health Check — dono backends ──
async function checkApi() {
  const pill = document.getElementById("api-status");
  const apiUrl = currentEngine === "maha" ? API_MAHA : API_PARROT;

  try {
    const r = await fetch(`${apiUrl}/health`, { signal: AbortSignal.timeout(4000) });
    if (r.ok) {
      pill.textContent = "● API Connected";
      pill.classList.add("connected");
      pill.classList.remove("offline");
    } else {
      throw new Error();
    }
  } catch {
    pill.textContent = "● API Offline";
    pill.classList.remove("connected");
    pill.classList.add("offline");
  }
}

// ── Engine Toggle ──
function selectEngine(engine, el) {
  currentEngine = engine;

  document.querySelectorAll(".eng-btn").forEach(b => b.classList.remove("active"));
  el.classList.add("active");

  document.getElementById("engine-info").innerHTML = ENGINE_INFO[engine];
  document.getElementById("tts-speaker").innerHTML = ENGINE_SPEAKERS[engine];
  document.getElementById("tts-lang").innerHTML    = ENGINE_LANGUAGES[engine];

  // Port chip update karo footer mein
  const chip = document.querySelector(".chip strong:last-child");
  if (chip) chip.textContent = engine === "maha" ? "8001" : "8000";

  // API status re-check karo naye engine ke liye
  const pill = document.getElementById("api-status");
  pill.textContent = "● Checking...";
  pill.classList.remove("connected", "offline");
  checkApi();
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
  }, 300);
}

function finishProgress() {
  clearInterval(progressInterval);
  document.getElementById("progress-fill").style.width = "100%";
  setTimeout(() => document.getElementById("progress").classList.add("hidden"), 700);
}

// ── Synthesize ──
async function synthesize() {
  const text = document.getElementById("tts-text").value.trim();
  if (!text) { showToast("⚠ Please enter some text first."); return; }

  const pill = document.getElementById("api-status");
  if (!pill.classList.contains("connected")) {
    const port = currentEngine === "maha" ? "8001" : "8000";
    showToast(`⚠ API offline — please start ${currentEngine.toUpperCase()} backend on port ${port}.`);
    return;
  }

  const btn = document.getElementById("synth-btn");
  btn.disabled = true;
  btn.innerHTML = `<div class="spinner"></div> Synthesizing...`;
  showProgress("Encoding text...");

  // Engine ke hisaab se sahi API URL
  const apiUrl = currentEngine === "maha" ? API_MAHA : API_PARROT;

  try {
    const body = new FormData();
    body.append("text",        text);
    body.append("engine",      currentEngine);
    body.append("language",    document.getElementById("tts-lang").value);
    body.append("speaker",     document.getElementById("tts-speaker").value);
    body.append("speed",       document.getElementById("speed").value);
    body.append("pitch",       document.getElementById("pitch").value);
    body.append("energy",      document.getElementById("energy").value);
    body.append("sample_rate", document.getElementById("sample-rate").value);
    body.append("format",      document.getElementById("output-format").value);

    animateProgress([
      "Loading model...",
      "Generating mel-spectrogram...",
      "Running vocoder...",
      "Encoding output..."
    ]);

    const res = await fetch(`${apiUrl}/api/tts/synthesize`, { method: "POST", body });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Server error ${res.status}`);
    }

    outputBlob = await res.blob();
    finishProgress();

    document.getElementById("output-audio").src = URL.createObjectURL(outputBlob);
    document.getElementById("result-box").classList.remove("hidden");
    drawWaveform("output-wave");

    const port = currentEngine === "maha" ? "8001" : "8000";
    document.getElementById("audio-meta").textContent =
      `${(outputBlob.size / 1024).toFixed(1)} KB  |  Engine: ${currentEngine.toUpperCase()}  |  Port: ${port}`;

    showToast("✓ Speech synthesized successfully!");

  } catch (err) {
    finishProgress();
    showToast("❌ Error: " + err.message);
    console.error("TTS Error:", err);
  } finally {
    btn.disabled = false;
    btn.innerHTML = `
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
        <polygon points="5 3 19 12 5 21 5 3"/>
      </svg>
      Synthesize Speech`;
  }
}

// ── Download ──
function downloadAudio() {
  if (!outputBlob) { showToast("ℹ No audio to download."); return; }
  const fmt = document.getElementById("output-format").value;
  const a   = document.createElement("a");
  a.href    = URL.createObjectURL(outputBlob);
  a.download = `tts_output_${currentEngine}.${fmt}`;
  a.click();
}

// ── Reset ──
function resetAll() {
  document.getElementById("tts-text").value = "";
  document.getElementById("char-count").textContent = "0";
  document.getElementById("result-box").classList.add("hidden");
  outputBlob = null;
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