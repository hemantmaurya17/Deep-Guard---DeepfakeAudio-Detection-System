"""
Voice Clone Studio — FastAPI Backend
Multiple reference audio support (1-5 files)
Port: 8002
"""

import os
import uuid
import torch
import tempfile
import logging
from pathlib import Path
from typing import List

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Voice Clone Studio API",
    description="Coqui XTTS-v2 — multiple reference audio support",
    version="3.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Device — CPU force (GPU VRAM kam hai) ──
device = "cpu"
logger.info(f"Device: {device}")

tts_model = None

def load_model():
    global tts_model
    from TTS.api import TTS
    logger.info("XTTS-v2 model load ho raha hai...")
    tts_model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    logger.info("Model ready!")

@app.on_event("startup")
async def startup_event():
    load_model()

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

SUPPORTED_LANGUAGES = [
    "en", "es", "fr", "de", "it", "pt", "pl", "tr",
    "ru", "nl", "cs", "ar", "zh-cn", "ja", "hu", "ko", "hi"
]


# ── GET /health ──
@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "device": device,
        "model_loaded": tts_model is not None,
        "cuda_available": torch.cuda.is_available()
    }


# ── GET /languages ──
@app.get("/languages")
def get_languages():
    return {"supported_languages": SUPPORTED_LANGUAGES}


# ── POST /api/clone ──
# Multiple reference audios accept karta hai (1-5)
@app.post("/api/clone")
async def api_clone(
    speaker_audio: List[UploadFile] = File(...),
    text: str = Form(...),
    language: str = Form("hi"),
    speed: float = Form(1.0),
    temperature: float = Form(0.75),
):
    if tts_model is None:
        raise HTTPException(status_code=503, detail="Model abhi load nahi hua.")

    if language not in SUPPORTED_LANGUAGES:
        raise HTTPException(status_code=400, detail=f"Language '{language}' supported nahi.")

    if not text.strip():
        raise HTTPException(status_code=400, detail="Text khali hai.")

    if len(speaker_audio) == 0:
        raise HTTPException(status_code=400, detail="Kam se kam ek reference audio chahiye.")

    if len(speaker_audio) > 5:
        raise HTTPException(status_code=400, detail="Maximum 5 reference audios allowed.")

    speed       = max(0.5, min(2.0, speed))
    temperature = max(0.1, min(1.0, temperature))

    speaker_paths = []

    try:
        # Saari reference files temp mein save karo
        for audio in speaker_audio:
            suffix = Path(audio.filename or "ref.wav").suffix or ".wav"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(await audio.read())
                speaker_paths.append(tmp.name)

        logger.info(
            f"Synthesizing | refs={len(speaker_paths)} lang={language} "
            f"speed={speed} temp={temperature} | '{text[:60]}'"
        )

        output_path = str(OUTPUT_DIR / f"{uuid.uuid4()}.wav")

        # XTTS — multiple speaker_wav list pass karo
        tts_model.tts_to_file(
            text=text,
            speaker_wav=speaker_paths,  # list of paths
            language=language,
            file_path=output_path,
            speed=speed,
        )

        logger.info(f"Done -> {output_path}")

        return FileResponse(
            path=output_path,
            media_type="audio/wav",
            filename="cloned_voice.wav",
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        for p in speaker_paths:
            try:
                os.unlink(p)
            except Exception:
                pass


# ── Backward compat ──
@app.post("/synthesize")
async def synthesize_alias(
    speaker_wav: List[UploadFile] = File(...),
    text: str = Form(...),
    language: str = Form("hi"),
    speed: float = Form(1.0),
    temperature: float = Form(0.75),
):
    return await api_clone(
        speaker_audio=speaker_wav,
        text=text,
        language=language,
        speed=speed,
        temperature=temperature,
    )