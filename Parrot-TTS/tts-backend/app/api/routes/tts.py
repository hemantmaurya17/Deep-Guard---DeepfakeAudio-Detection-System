# app/api/routes/tts.py

import io
import base64
import numpy as np
from scipy.io.wavfile import write as wav_write
from fastapi import APIRouter, HTTPException, Form
from fastapi.responses import StreamingResponse

from app.schemas.tts_schema import TTSRequest
from app.services.tts_service import tts_service
from app.core.config import SPEAKER_MAP, FRONTEND_SPEAKER_MAP

router = APIRouter()


def _audio_to_buffer(audio: np.ndarray, sample_rate: int) -> io.BytesIO:
    """Audio array ko WAV buffer mein convert karo"""
    audio_int16 = (audio * 32768).astype(np.int16)
    buf = io.BytesIO()
    wav_write(buf, sample_rate, audio_int16)
    buf.seek(0)
    return buf


def _resolve_speaker(speaker: str) -> str:
    """
    Frontend speaker ya Parrot speaker dono accept karo.
    Unknown speaker pe default hi_f return karo.
    """
    if speaker in SPEAKER_MAP:
        return speaker
    mapped = FRONTEND_SPEAKER_MAP.get(speaker, "hi_f")
    return mapped if mapped in SPEAKER_MAP else "hi_f"


# ── Endpoint 1: JSON body → WAV file ──
@router.post("/generate")
def generate_wav(request: TTSRequest):
    """
    JSON body se audio generate karo — WAV file return hogi.

    ```json
    {
        "text": "नमस्ते दुनिया",
        "speaker": "hi_f",
        "transliteration": false
    }
    ```
    """
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    speaker = _resolve_speaker(request.speaker)

    try:
        result = tts_service.generate(
            text=request.text,
            speaker=speaker,
            transliteration=request.transliteration,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS generation failed: {str(e)}")

    buf = _audio_to_buffer(result["audio"], result["sample_rate"])

    return StreamingResponse(
        buf,
        media_type="audio/wav",
        headers={"Content-Disposition": f"attachment; filename=parrot_{speaker}.wav"},
    )


# ── Endpoint 2: JSON body → Base64 JSON ──
@router.post("/generate/base64")
def generate_base64(request: TTSRequest):
    """
    JSON body se audio generate karo — Base64 JSON return hoga.
    Frontend mein directly play karne ke liye useful.
    """
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    speaker = _resolve_speaker(request.speaker)

    try:
        result = tts_service.generate(
            text=request.text,
            speaker=speaker,
            transliteration=request.transliteration,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS generation failed: {str(e)}")

    buf = _audio_to_buffer(result["audio"], result["sample_rate"])
    audio_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    return {
        "speaker": speaker,
        "sample_rate": result["sample_rate"],
        "audio_base64": audio_b64,
        "format": "wav",
    }


# ── Endpoint 3: FormData → WAV file (Frontend compatible) ──
@router.post("/synthesize")
async def synthesize(
    text: str = Form(...),
    engine: str = Form("parrot"),
    language: str = Form("hi"),
    speaker: str = Form("hi_f"),
    speed: float = Form(1.0),
    pitch: float = Form(1.0),
    energy: float = Form(1.0),
    sample_rate: int = Form(16000),
    format: str = Form("wav"),
):
    """
    Frontend compatible endpoint — FormData accept karta hai.
    TTS Studio frontend seedha is endpoint ko call karta hai.
    """
    if not text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    parrot_speaker = _resolve_speaker(speaker)

    try:
        result = tts_service.generate(text=text, speaker=parrot_speaker)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS generation failed: {str(e)}")

    buf = _audio_to_buffer(result["audio"], result["sample_rate"])

    return StreamingResponse(buf, media_type="audio/wav")
