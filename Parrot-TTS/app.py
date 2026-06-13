"""
Parrot TTS — FastAPI Backend
=============================
Run:
    uvicorn app:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
    GET  /                        → Health check
    GET  /speakers                → List available speakers
    POST /tts                     → Generate audio (returns WAV file)
    POST /tts/base64              → Generate audio (returns base64 JSON)
"""

import io
import base64
import numpy as np
from scipy.io.wavfile import write as wav_write
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional

# Import inference function and speaker map from infer.py
from infer import text_to_speech, SPEAKER_MAP

# ============================================================
app = FastAPI(
    title="Parrot TTS API",
    description="Multilingual Text-to-Speech using Parrot TTS (HuBERT + HiFi-GAN)",
    version="1.0.0"
)

# ============================================================
# Request schema
# ============================================================
class TTSRequest(BaseModel):
    text: str
    speaker: Optional[str] = "hi_f"
    transliteration: Optional[bool] = False

    class Config:
        json_schema_extra = {
            "example": {
                "text": "नमस्ते, यह एक परीक्षण है।",
                "speaker": "hi_f",
                "transliteration": False
            }
        }


# ============================================================
# Routes
# ============================================================

@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "message": "Parrot TTS API is running 🚀"}


@app.get("/speakers", tags=["Info"])
def get_speakers():
    """List all available speakers with their IDs."""
    return {
        "speakers": [
            {"key": k, "id": v, "language": k.split("_")[0], "gender": k.split("_")[1]}
            for k, v in SPEAKER_MAP.items()
        ]
    }


@app.post("/tts", tags=["TTS"], response_class=StreamingResponse)
def tts_wav(request: TTSRequest):
    """
    Generate speech and return a WAV audio file.

    - **text**: Input text (any supported language)
    - **speaker**: Speaker key e.g. hi_f, en_m, gu_f (default: hi_f)
    - **transliteration**: Use transliterated cleaners (default: false)
    """
    if request.speaker not in SPEAKER_MAP:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid speaker '{request.speaker}'. Valid options: {list(SPEAKER_MAP.keys())}"
        )

    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    try:
        result = text_to_speech(
            text=request.text,
            speaker=request.speaker,
            transliteration=request.transliteration
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS generation failed: {str(e)}")

    # Write audio to in-memory buffer
    audio_int16 = (result["audio"] * 32768).astype(np.int16)
    buf = io.BytesIO()
    wav_write(buf, result["sample_rate"], audio_int16)
    buf.seek(0)

    filename = f"parrot_{request.speaker}.wav"
    return StreamingResponse(
        buf,
        media_type="audio/wav",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


@app.post("/tts/base64", tags=["TTS"])
def tts_base64(request: TTSRequest):
    """
    Generate speech and return audio as base64-encoded WAV in JSON.

    Useful for web frontends that consume JSON responses.
    """
    if request.speaker not in SPEAKER_MAP:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid speaker '{request.speaker}'. Valid options: {list(SPEAKER_MAP.keys())}"
        )

    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    try:
        result = text_to_speech(
            text=request.text,
            speaker=request.speaker,
            transliteration=request.transliteration
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS generation failed: {str(e)}")

    # Encode to base64
    audio_int16 = (result["audio"] * 32768).astype(np.int16)
    buf = io.BytesIO()
    wav_write(buf, result["sample_rate"], audio_int16)
    audio_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    return {
        "speaker": request.speaker,
        "sample_rate": result["sample_rate"],
        "audio_base64": audio_b64,
        "format": "wav"
    }
