# app/api/routes/speakers.py

from fastapi import APIRouter
from app.schemas.tts_schema import SpeakersResponse, SpeakerInfo

router = APIRouter()

SPEAKERS = [
    SpeakerInfo(key="female_1", label="Female — Priya"),
    SpeakerInfo(key="female_2", label="Female — Ananya"),
    SpeakerInfo(key="male_1",   label="Male — Arjun"),
    SpeakerInfo(key="male_2",   label="Male — Rahul"),
    SpeakerInfo(key="neutral",  label="Neutral"),
]


@router.get("/", response_model=SpeakersResponse)
def get_speakers():
    return SpeakersResponse(speakers=SPEAKERS)
