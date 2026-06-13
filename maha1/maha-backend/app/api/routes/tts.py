# app/api/routes/tts.py

import io
import traceback
import numpy as np
from scipy.io.wavfile import write as wav_write
from fastapi import APIRouter, HTTPException, Form
from fastapi.responses import StreamingResponse

from app.schemas.tts_schema import TTSRequest
from app.services.tts_service import tts_service

router = APIRouter()


def _audio_to_buffer(audio: np.ndarray, sample_rate: int) -> io.BytesIO:
    buf = io.BytesIO()
    wav_write(buf, sample_rate, audio)
    buf.seek(0)
    return buf


# ── Endpoint 1: JSON → WAV ──
@router.post("/generate")
def generate_wav(request: TTSRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    try:
        result = tts_service.generate(
            text=request.text,
            speaker=request.speaker,
            language=request.language,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS generation failed: {traceback.format_exc()}")

    buf = _audio_to_buffer(result["audio"], result["sample_rate"])
    return StreamingResponse(
        buf,
        media_type="audio/wav",
        headers={"Content-Disposition": "attachment; filename=maha_output.wav"},
    )


# ── Endpoint 2: FormData → WAV (Frontend compatible) ──
@router.post("/synthesize")
async def synthesize(
    text: str = Form(...),
    engine: str = Form("maha"),
    language: str = Form("hi"),
    speaker: str = Form("female_1"),
    speed: float = Form(1.0),
    pitch: float = Form(1.0),
    energy: float = Form(1.0),
    sample_rate: int = Form(22050),
    format: str = Form("wav"),
):
    if not text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    try:
        result = tts_service.generate(
            text=text,
            speaker=speaker,
            language=language,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS generation failed: {traceback.format_exc()}")

    buf = _audio_to_buffer(result["audio"], result["sample_rate"])
    return StreamingResponse(buf, media_type="audio/wav")