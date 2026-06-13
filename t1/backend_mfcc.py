"""
================================================
  MFCC + GMM — FastAPI Backend
  Conda Env : audio_ml
  Location  : ~/Desktop/t1/
  Run       : uvicorn backend_mfcc:app --port 8004 --reload
  Models    : gmm_real.pkl + gmm_fake.pkl (pretrained)
  NOTE      : extract_mfcc matches Untitled1.ipynb exactly
              n_mfcc=20, sr=16000, 2sec padding (wrap)
================================================
"""

import os
import shutil
import tempfile
import numpy as np
import librosa
import pickle

from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# ── App Setup ──────────────────────────────────
app = FastAPI(title="MFCC + GMM Detection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Paths ──────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
GMM_REAL_PATH = os.path.join(BASE_DIR, "gmm_real.pkl")
GMM_FAKE_PATH = os.path.join(BASE_DIR, "gmm_fake.pkl")

# ── Load GMM Models at Startup ─────────────────
print("[INFO] GMM models load ho rahe hain...")
try:
    with open(GMM_REAL_PATH, "rb") as f:
        gmm_real = pickle.load(f)
    with open(GMM_FAKE_PATH, "rb") as f:
        gmm_fake = pickle.load(f)
    MODEL_LOADED = True
    print("[INFO] gmm_real.pkl aur gmm_fake.pkl loaded successfully.")
except Exception as e:
    gmm_real     = None
    gmm_fake     = None
    MODEL_LOADED = False
    print(f"[ERROR] GMM load failed: {e}")


# ══════════════════════════════════════════════
#  MFCC FEATURE EXTRACTION
#  Exactly matches Untitled1.ipynb training code
# ══════════════════════════════════════════════
def extract_mfcc(audio_path: str) -> np.ndarray:
    """
    Notebook ke saath exactly match karta hai:
      - sr=16000
      - n_mfcc=20
      - minimum 2 sec padding (wrap mode)
    Returns: (frames, 20)
    """
    y, sr = librosa.load(audio_path, sr=16000, mono=True)

    # Minimum 2 sec — same as notebook
    if len(y) < sr * 2:
        pad = sr * 2 - len(y)
        y = np.pad(y, (0, pad), mode='wrap')

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    return mfcc.T   # (frames, 20)


def extract_full_features(audio_path: str) -> dict:
    """Extra audio features for frontend charts/radar."""
    try:
        y, sr = librosa.load(audio_path, sr=16000, mono=True)

        spec_cent = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        spec_flat = float(np.mean(librosa.feature.spectral_flatness(y=y)))
        zcr       = float(np.mean(librosa.feature.zero_crossing_rate(y)))
        rms       = librosa.feature.rms(y=y)[0]
        rms_var   = float(np.var(rms))

        f0, _, _ = librosa.pyin(y, fmin=80, fmax=400, sr=sr)
        f0_clean  = f0[~np.isnan(f0)] if f0 is not None else np.array([0])
        pitch_std = float(np.std(f0_clean)) if len(f0_clean) > 0 else 0.0

        def norm(val, lo, hi):
            return round(float(np.clip((val - lo) / (hi - lo + 1e-8), 0, 1)), 4)

        return {
            "spectral" : norm(spec_cent, 500, 4000),
            "pitch"    : norm(pitch_std, 0, 50),
            "temporal" : norm(1 - rms_var * 100, 0, 1),
            "noise"    : round(spec_flat, 4),
            "zcr"      : round(zcr, 4),
            "flatness" : round(spec_flat, 4),
            "artifacts": bool(spec_flat > 0.1 or zcr > 0.15),
        }
    except Exception as e:
        print(f"[WARN] Feature extraction failed: {e}")
        return {
            "spectral": 0.0, "pitch": 0.0, "temporal": 0.0,
            "noise": 0.0, "zcr": 0.0, "flatness": 0.0,
            "artifacts": False
        }


# ══════════════════════════════════════════════
#  HEALTH CHECK
# ══════════════════════════════════════════════
@app.get("/health")
def health():
    return {
        "status"      : "ok",
        "model"       : "MFCC+GMM",
        "model_loaded": MODEL_LOADED,
        "gmm_real"    : os.path.exists(GMM_REAL_PATH),
        "gmm_fake"    : os.path.exists(GMM_FAKE_PATH),
    }


# ══════════════════════════════════════════════
#  MFCC + GMM DETECTION ENDPOINT
#  POST /api/detect
# ══════════════════════════════════════════════
@app.post("/api/detect")
async def detect_audio(
    audio      : UploadFile = File(...),
    sensitivity: int        = Form(default=5),
):
    if not MODEL_LOADED:
        return JSONResponse(status_code=503, content={
            "error": "GMM models load nahi hue. gmm_real.pkl aur gmm_fake.pkl check karo."
        })

    tmp_path = None
    try:
        # ── Save uploaded audio ──
        suffix = os.path.splitext(audio.filename)[1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(audio.file, tmp)
            tmp_path = tmp.name

        # ── Extract MFCC — same as notebook ──
        features = extract_mfcc(tmp_path)

        # ── GMM scoring — same as notebook predict() ──
        score_real = gmm_real.score(features)
        score_fake = gmm_fake.score(features)

        print(f"[INFO] Real score: {score_real:.4f} | Fake score: {score_fake:.4f}")

        # ── Decision — exactly notebook logic ──
        is_fake = score_fake > score_real

        # ── Convert to 0-1 probability (softmax) ──
        ll_max     = max(score_real, score_fake)
        exp_r      = np.exp(score_real - ll_max)
        exp_f      = np.exp(score_fake - ll_max)
        total      = exp_r + exp_f
        real_score = round(float(exp_r / total), 4)
        fake_score = round(float(exp_f / total), 4)
        confidence = round(abs(real_score - fake_score), 4)

        # ── Extra features for charts ──
        feat = extract_full_features(tmp_path)

        return {
            "verdict"       : "DEEPFAKE DETECTED" if is_fake else "GENUINE VOICE",
            "is_fake"       : bool(is_fake),
            "suspicious"    : False,
            "real_score"    : real_score,
            "fake_score"    : fake_score,
            "confidence"    : confidence,
            "log_like_real" : round(float(score_real), 4),
            "log_like_fake" : round(float(score_fake), 4),
            "model_used"    : "MFCC+GMM",
            **feat
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

    finally:
        if tmp_path and os.path.exists(tmp_path):
            try: os.unlink(tmp_path)
            except: pass


# ══════════════════════════════════════════════
#  RUN
# ══════════════════════════════════════════════
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend_mfcc:app", host="0.0.0.0", port=8004, reload=True)