"""
MahaTTS — FastAPI Backend
==========================
Run:
    uvicorn main:app --host 0.0.0.0 --port 8001 --reload
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import tts, health, speakers

app = FastAPI(
    title="MahaTTS API",
    description="Multilingual Indian TTS using MahaTTS",
    version="1.0.0",
)

# ── CORS ──
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ──
app.include_router(health.router,   tags=["Health"])
app.include_router(speakers.router, prefix="/speakers", tags=["Speakers"])
app.include_router(tts.router,      prefix="/api/tts",  tags=["TTS"])
