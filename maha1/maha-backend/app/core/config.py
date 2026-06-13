# app/core/config.py



from pathlib import Path

MAHA_ROOT    = Path("/home/hemant/Desktop/maha1")
REF_WAVS_DIR = MAHA_ROOT / "infer_ref_wavs"

LANG_MODEL_MAP = {
    "en": "Smolie-en",
    "hi": "Smolie-in",
    "mr": "Smolie-in",
    "bn": "Smolie-in",
    "te": "Smolie-in",
    "ta": "Smolie-in",
    "gu": "Smolie-in",
    "kn": "Smolie-in",
    "or": "Smolie-in",
    "pa": "Smolie-in",
}

LANG_NAME_MAP = {
    "hi": "hindi",
    "mr": "marathi",
    "bn": "bengali",
    "te": "telugu",
    "ta": "tamil",
    "gu": "gujarati",
    "kn": "kannada",
    "or": "odia",
    "pa": "punjabi",
}

SPEAKER_MAP = {
    "female_1": "2272_152282_000019_000001",
    "female_2": "2272_152282_000019_000001",
    "male_1":   "2272_152282_000019_000001",
    "male_2":   "2272_152282_000019_000001",
    "neutral":  "2272_152282_000019_000001",
}
