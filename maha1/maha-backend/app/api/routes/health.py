# app/api/routes/health.py

from fastapi import APIRouter

router = APIRouter()


@router.get("/")
def root():
    return {"status": "ok", "message": "MahaTTS API is running 🚀"}


@router.get("/health")
def health():
    return {"status": "ok"}
