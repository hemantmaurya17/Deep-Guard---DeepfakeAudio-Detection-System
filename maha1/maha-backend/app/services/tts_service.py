# app/services/tts_service.py
"""
MahaTTS inference service — lazy loading with GPU memory management.

Fix: Sirf ek model ek waqt GPU pe load rahega.
     Dusra model maangne pe pehle wala unload hoga.
"""

import gc
import glob
import torch
from maha_tts import load_models, infer_tts, config as maha_config

from app.core.config import (
    REF_WAVS_DIR,
    LANG_MODEL_MAP,
    LANG_NAME_MAP,
    SPEAKER_MAP,
)


class MahaTTSService:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔄 MahaTTS Service ready on {self.device}")
        print(f"   Strategy: ONE model at a time (GPU memory safe)")

        # Sirf ek model ek waqt
        self._current_model_name = None
        self._current_models     = None  # (diff_model, ts_model, vocoder, diffuser)

    def _unload_current(self):
        """GPU se current model hatao — memory free karo."""
        if self._current_models is not None:
            print(f"   🗑️  Unloading {self._current_model_name} from GPU...")
            diff_model, ts_model, vocoder, diffuser = self._current_models
            del diff_model, ts_model, vocoder, diffuser
            self._current_models     = None
            self._current_model_name = None
            torch.cuda.empty_cache()
            gc.collect()
            print(f"   ✅ GPU memory freed")

    def _get_model(self, model_name: str):
        """
        Model load karo — agar dusra model load hai toh pehle unload karo.
        """
        if self._current_model_name == model_name:
            # Sahi model pehle se loaded hai
            return self._current_models

        # Pehle wala unload karo
        self._unload_current()

        # Naya load karo
        print(f"   📦 Loading {model_name}...")
        diff_model, ts_model, vocoder, diffuser = load_models(model_name, self.device)
        self._current_models     = (diff_model, ts_model, vocoder, diffuser)
        self._current_model_name = model_name
        print(f"   ✅ {model_name} ready!")
        return self._current_models

    def generate(self, text: str, speaker: str = "female_1", language: str = "hi") -> dict:
        """text → audio numpy array + sample_rate"""

        # ── Model select karo ──
        model_name = LANG_MODEL_MAP.get(language, "Smolie-in")
        diff_model, ts_model, vocoder, diffuser = self._get_model(model_name)

        # ── Reference wavs ──
        ref_folder = SPEAKER_MAP.get(speaker, list(SPEAKER_MAP.values())[0])
        ref_path   = REF_WAVS_DIR / ref_folder
        ref_clips  = glob.glob(str(ref_path / "*.wav"))

        if not ref_clips:
            raise ValueError(f"No reference wavs found at: {ref_path}")

        # ── Inference ──
        if model_name == "Smolie-en":
            # English: language param nahi (eng.ipynb pattern)
            audio, sr = infer_tts(
                text, ref_clips, diffuser, diff_model, ts_model, vocoder
            )
        else:
            # Indian: language tensor chahiye (hindi.ipynb pattern)
            lang_name   = LANG_NAME_MAP.get(language, "hindi")
            lang_index  = maha_config.lang_index[lang_name]
            lang_tensor = torch.tensor(lang_index).to(self.device).unsqueeze(0)

            audio, sr = infer_tts(
                text, ref_clips, diffuser, diff_model, ts_model, vocoder, lang_tensor
            )

        return {"audio": audio, "sample_rate": sr}


# ── Global singleton ──
tts_service = MahaTTSService()