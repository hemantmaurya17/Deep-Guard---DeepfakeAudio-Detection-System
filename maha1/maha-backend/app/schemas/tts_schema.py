# app/schemas/tts_schema.py

from pydantic import BaseModel, Field
from typing import Optional, List


class TTSRequest(BaseModel):
    text: str = Field(..., example="Namaste, main ek AI voice assistant hun.")
    speaker: Optional[str] = Field("female_1", example="female_1")
    language: Optional[str] = Field("hi", example="hi")

    class Config:
        json_schema_extra = {
            "example": {
                "text": "Namaste, main ek AI voice assistant hun.",
                "speaker": "female_1",
                "language": "hi",
            }
        }


class SpeakerInfo(BaseModel):
    key: str
    label: str


class SpeakersResponse(BaseModel):
    speakers: List[SpeakerInfo]
