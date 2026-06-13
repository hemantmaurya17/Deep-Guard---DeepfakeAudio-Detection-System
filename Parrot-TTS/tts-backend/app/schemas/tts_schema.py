# app/schemas/tts_schema.py

from pydantic import BaseModel, Field
from typing import Optional, List


class TTSRequest(BaseModel):
    """JSON body ke liye schema — /api/tts/generate endpoint"""
    text: str = Field(..., example="नमस्ते, यह एक परीक्षण है।")
    speaker: Optional[str] = Field("hi_f", example="hi_f")
    transliteration: Optional[bool] = Field(False)

    class Config:
        json_schema_extra = {
            "example": {
                "text": "नमस्ते, यह एक परीक्षण है।",
                "speaker": "hi_f",
                "transliteration": False,
            }
        }


class SpeakerInfo(BaseModel):
    key: str
    id: int
    language: str
    gender: str


class SpeakersResponse(BaseModel):
    speakers: List[SpeakerInfo]