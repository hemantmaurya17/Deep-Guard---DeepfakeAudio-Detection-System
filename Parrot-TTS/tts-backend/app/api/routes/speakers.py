# app/api/routes/speakers.py

from fastapi import APIRouter
from app.core.config import SPEAKER_MAP
from app.schemas.tts_schema import SpeakersResponse, SpeakerInfo

router = APIRouter()


@router.get("/", response_model=SpeakersResponse)
def get_speakers():
    """Saare available speakers ki list"""
    speakers = [
        SpeakerInfo(
            key=k,
            id=v,
            language=k.split("_")[0],
            gender=k.split("_")[1],
        )
        for k, v in SPEAKER_MAP.items()
    ]
    return SpeakersResponse(speakers=speakers)
