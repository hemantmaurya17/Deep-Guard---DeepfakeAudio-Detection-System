"""
================================================
  Speaker Verification — FastAPI Backend
  Conda Env : speaker_env
  Run       : uvicorn backend:app --port 8003 --reload
  Models    : SpeechBrain ECAPA-TDNN
================================================
"""

import os
import shutil
import tempfile
import numpy as np
import librosa

from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from typing import List

# ── App Setup ──────────────────────────────────
app = FastAPI(title="Speaker Verification API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Paths ──────────────────────────────────────
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
REAL_SAMPLES_DIR = os.path.join(BASE_DIR, "real_samples")
PRETRAINED_DIR   = os.path.join(BASE_DIR, "pretrained_models")

# ── Load Model Once at Startup ─────────────────
print("[INFO] Loading ECAPA-TDNN model...")
try:
    from speechbrain.inference import SpeakerRecognition
    spk_model = SpeakerRecognition.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=PRETRAINED_DIR
    )
    MODEL_LOADED = True
    print("[INFO] Model loaded successfully.")
except Exception as e:
    spk_model    = None
    MODEL_LOADED = False
    print(f"[ERROR] Model load failed: {e}")


# ══════════════════════════════════════════════
#  HEALTH CHECK
# ══════════════════════════════════════════════
@app.get("/health")
def health():
    return {
        "status"      : "ok",
        "model_loaded": MODEL_LOADED,
        "real_samples": len([
            f for f in os.listdir(REAL_SAMPLES_DIR)
            if f.endswith((".wav", ".flac", ".mp3"))
        ]) if os.path.exists(REAL_SAMPLES_DIR) else 0
    }


# ══════════════════════════════════════════════
#  SPEAKER VERIFICATION ENDPOINT
#  POST /api/verify
#  Accepts: test_audio (file) + optional real_samples (files)
#           threshold (float, default 0.70)
# ══════════════════════════════════════════════
@app.post("/api/verify")
async def verify_speaker(
    test_audio  : UploadFile      = File(...),
    real_samples: List[UploadFile] = File(default=[]),
    threshold   : float            = Form(default=0.70),
):
    if not MODEL_LOADED:
        return JSONResponse(status_code=503, content={"error": "Model not loaded"})

    tmp_files = []   # cleanup list

    try:
        # ── Save test audio to temp file ──
        test_suffix = os.path.splitext(test_audio.filename)[1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=test_suffix) as tmp:
            shutil.copyfileobj(test_audio.file, tmp)
            test_path = tmp.name
        tmp_files.append(test_path)

        # ── Determine real sample paths ──
        # Priority: uploaded files > real_samples folder
        ref_paths = []

        if real_samples and real_samples[0].filename:
            # Frontend ne real samples upload kiye hain
            for rs in real_samples:
                suffix = os.path.splitext(rs.filename)[1] or ".wav"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    shutil.copyfileobj(rs.file, tmp)
                    ref_paths.append((rs.filename, tmp.name))
                tmp_files.append(tmp.name)
        else:
            # real_samples folder se lo
            if not os.path.exists(REAL_SAMPLES_DIR):
                return JSONResponse(
                    status_code=400,
                    content={"error": f"real_samples folder not found at {REAL_SAMPLES_DIR}"}
                )
            for fname in sorted(os.listdir(REAL_SAMPLES_DIR)):
                if fname.endswith((".wav", ".flac", ".mp3")):
                    ref_paths.append((fname, os.path.join(REAL_SAMPLES_DIR, fname)))

        if not ref_paths:
            return JSONResponse(
                status_code=400,
                content={"error": "No real samples found. Upload files or add to real_samples folder."}
            )

        # ── Run Speaker Verification ──
        per_file_scores = []
        raw_scores      = []

        for fname, ref_path in ref_paths:
            try:
                score, pred = spk_model.verify_files(ref_path, test_path)
                s = float(score)
                raw_scores.append(s)
                per_file_scores.append({
                    "file" : fname,
                    "score": round(s, 4),
                })
            except Exception as e:
                per_file_scores.append({
                    "file" : fname,
                    "score": 0.0,
                    "error": str(e)
                })

        if not raw_scores:
            return JSONResponse(status_code=500, content={"error": "All comparisons failed"})

        avg_score = round(float(np.mean(raw_scores)), 4)
        thr_high  = float(threshold)
        thr_low   = round(thr_high - 0.15, 2)   # suspicious zone lower bound

        # ── Decision Logic ──
        if avg_score > thr_high:
            is_fake    = False
            suspicious = False
            verdict    = "GENUINE VOICE"
        elif avg_score > thr_low:
            is_fake    = False
            suspicious = True
            verdict    = "SUSPICIOUS"
        else:
            is_fake    = True
            suspicious = False
            verdict    = "DEEPFAKE DETECTED"

        real_score = avg_score
        fake_score = round(1.0 - avg_score, 4)

        # ── Audio Features (for chart) ──
        features = extract_features(test_path)

        return {
            "verdict"        : verdict,
            "is_fake"        : is_fake,
            "suspicious"     : suspicious,
            "avg_score"      : avg_score,
            "real_score"     : real_score,
            "fake_score"     : fake_score,
            "threshold_high" : thr_high,
            "threshold_low"  : thr_low,
            "per_file_scores": per_file_scores,
            "model_used"     : "ECAPA-TDNN",
            "confidence"     : round(abs(avg_score - 0.5) * 2, 4),
            **features
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

    finally:
        for f in tmp_files:
            try: os.unlink(f)
            except: pass


# ══════════════════════════════════════════════
#  AUDIO FEATURE EXTRACTION (for charts)
# ══════════════════════════════════════════════
def extract_features(audio_path: str) -> dict:
    """
    Extract audio features for radar + feature grid display.
    Returns normalized scores (0-1) for frontend charts.
    """
    try:
        y, sr = librosa.load(audio_path, sr=16000, mono=True)

        # MFCC
        mfcc      = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_mean = float(np.mean(np.abs(mfcc)))

        # Spectral features
        spec_cent   = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        spec_flat   = float(np.mean(librosa.feature.spectral_flatness(y=y)))
        spec_bw     = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))

        # ZCR
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)))

        # Pitch (F0)
        f0, voiced, _ = librosa.pyin(y, fmin=80, fmax=400, sr=sr)
        f0_clean      = f0[~np.isnan(f0)] if f0 is not None else np.array([0])
        pitch_std     = float(np.std(f0_clean)) if len(f0_clean) > 0 else 0.0

        # RMS energy variance (temporal coherence proxy)
        rms         = librosa.feature.rms(y=y)[0]
        rms_var     = float(np.var(rms))

        # Normalize to 0-1 range for radar chart
        def norm(val, lo, hi):
            return round(float(np.clip((val - lo) / (hi - lo + 1e-8), 0, 1)), 4)

        return {
            "spectral"  : norm(spec_cent, 500, 4000),
            "pitch"     : norm(pitch_std, 0, 50),
            "temporal"  : norm(1 - rms_var * 100, 0, 1),
            "noise"     : round(spec_flat, 4),
            "zcr"       : round(zcr, 4),
            "flatness"  : round(spec_flat, 4),
            "artifacts" : bool(spec_flat > 0.1 or zcr > 0.15),
            "mfcc_mean" : round(mfcc_mean, 4),
        }

    except Exception as e:
        print(f"[WARN] Feature extraction failed: {e}")
        return {
            "spectral": 0.0, "pitch": 0.0, "temporal": 0.0,
            "noise": 0.0, "zcr": 0.0, "flatness": 0.0,
            "artifacts": False, "mfcc_mean": 0.0
        }


# ══════════════════════════════════════════════
#  SAMPLES INFO ENDPOINT
#  GET /api/samples  →  list real_samples folder
# ══════════════════════════════════════════════
@app.get("/api/samples")
def list_samples():
    if not os.path.exists(REAL_SAMPLES_DIR):
        return {"samples": [], "count": 0}
    files = [
        f for f in sorted(os.listdir(REAL_SAMPLES_DIR))
        if f.endswith((".wav", ".flac", ".mp3"))
    ]
    return {"samples": files, "count": len(files)}


# ══════════════════════════════════════════════
#  RUN
# ══════════════════════════════════════════════
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend:app", host="0.0.0.0", port=8003, reload=True)