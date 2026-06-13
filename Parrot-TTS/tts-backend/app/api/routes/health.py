# app/api/routes/health.py

from fastapi import APIRouter

router = APIRouter()


@router.get("/")
def root():
    return {"status": "ok", "message": "Parrot TTS API is running 🚀"}


@router.get("/health")
def health():
    """Frontend health check — green dot dikhne ke liye"""
    return {"status": "ok"}
