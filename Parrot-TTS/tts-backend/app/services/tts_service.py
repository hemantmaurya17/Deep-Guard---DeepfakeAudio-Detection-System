# app/services/tts_service.py
"""
Saara model loading aur inference logic yahan hai.
Baaki files sirf is service ko call karti hain.
"""

import sys
import os
import pickle
import json
import yaml
import torch
import numpy as np
import librosa
from pathlib import Path
from langdetect import detect

from app.core.config import (
    PARROT_ROOT,
    SYMBOLS_PATH,
    TTE_CHECKPOINT,
    VOCODER_CHECKPOINT,
    VOCODER_CONFIG,
    TTE_CONFIG,
    SPEAKER_MAP,
    OUTPUT_DIR,
)

# Parrot-TTS project path add karo
sys.path.insert(0, str(PARROT_ROOT))
os.chdir(PARROT_ROOT)

from modules.data import DFATokenizer, get_mask_from_batch
from inference import LitParrot
from utils.vocoder.utils import AttrDict
from utils.vocoder.models import CodeGenerator
from utils.vocoder.dataset import MAX_WAV_VALUE
from utils.aligner.cleaners import (
    english_cleaners,
    nonenglish_cleaners,
    nonenglish_cleaners_no_transliteration,
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


class TTSService:
    """
    Singleton service — model sirf ek baar load hoga
    jab server start hoga.
    """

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
        self._load_models()

    def _load_models(self):
        print("🔄 Loading models...")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"   Device: {self.device}")

        # ── Symbols ──
        with open(SYMBOLS_PATH, "rb") as f:
            symbols = pickle.load(f)
        self.idx_to_token = {i: s for i, s in enumerate(symbols, start=1)}
        self.token_to_idx = {s: i for i, s in self.idx_to_token.items()}

        # ── TTE Config ──
        with open(TTE_CONFIG, "r") as f:
            self.data_config = yaml.safe_load(f)

        # ── TTE Model ──
        self.tte_model = LitParrot.load_from_checkpoint(str(TTE_CHECKPOINT))
        self.tte_model = self.tte_model.to(self.device)
        self.tte_model.eval()
        print("   TTE model loaded ✅")

        # ── Tokenizer ──
        self.tokenizer = DFATokenizer(
            Path(self.data_config["path"]["alignment_path"])
        )

        # ── Vocoder ──
        with open(VOCODER_CONFIG) as f:
            self.h = AttrDict(json.load(f))

        self.vocoder = CodeGenerator(self.h).to(self.device)
        state_dict = torch.load(str(VOCODER_CHECKPOINT), map_location=self.device)
        self.vocoder.load_state_dict(state_dict["generator"])
        self.vocoder.eval()
        print("   Vocoder loaded ✅")

        print("✅ All models ready!")

    def generate(self, text: str, speaker: str = "hi_f", transliteration: bool = False) -> dict:
        """
        Text → Audio

        Returns:
            { "audio": np.float32 array, "sample_rate": int }
        """
        # ── Language detection & cleaning ──
        lang = detect(text)
        if lang == "en":
            cleaned = english_cleaners(text)
        elif transliteration:
            cleaned = nonenglish_cleaners(text)
        else:
            cleaned = nonenglish_cleaners_no_transliteration(text)

        # ── Characters → Tokens ──
        characters = [c for c in cleaned if c in self.token_to_idx]
        characters = ["sil" if ch == " " else ch for ch in characters]

        phones = self.tokenizer.tokenize(" ".join(characters).split(" "))

        phones_tensor = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(phones, dtype=torch.long)],
            batch_first=True,
            padding_value=self.tokenizer.pad_idx,
        )

        batch = {
            "ids": "random",
            "speaker": torch.tensor([0], dtype=torch.long),
            "phones": phones_tensor,
            "codes": torch.nn.utils.rnn.pad_sequence(
                [torch.tensor([1], dtype=torch.long)],
                batch_first=True,
                padding_value=self.data_config["preprocess"]["hubert_codes"],
            ),
            "duration": torch.nn.utils.rnn.pad_sequence(
                [torch.tensor([1], dtype=torch.long)], batch_first=True
            ),
            "src_mask": get_mask_from_batch(phones_tensor, self.tokenizer.pad_idx),
        }

        batch = {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

        # ── TTE: Phones → HuBERT Codes ──
        with torch.no_grad():
            codes_str = " ".join(map(str, self.tte_model.infer(batch)[0]))

        # ── Vocoder: Codes → Waveform ──
        spkr_id = SPEAKER_MAP.get(speaker, 6)
        voc_input = {
            "code": torch.tensor(
                np.array([int(n) for n in codes_str.split()])
            ).unsqueeze(0).to(self.device),
            "spkr": torch.tensor([spkr_id]).unsqueeze(0).to(self.device),
        }

        with torch.no_grad():
            y_g_hat = self.vocoder(**voc_input)
            if isinstance(y_g_hat, tuple):
                y_g_hat = y_g_hat[0]

        audio = y_g_hat.squeeze() * MAX_WAV_VALUE
        audio = audio.detach().cpu().numpy().astype("int16")
        audio = librosa.util.normalize(audio.astype(np.float32))

        return {"audio": audio, "sample_rate": self.h.sampling_rate}


# ── Global singleton instance ──
tts_service = TTSService()
