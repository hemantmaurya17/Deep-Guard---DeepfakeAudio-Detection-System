import os
import sys
import torch
import yaml
import json
import pickle
import numpy as np
import librosa
from pathlib import Path
from scipy.io.wavfile import write
from langdetect import detect

# Fix project path
PROJECT_ROOT = Path(__file__).parent.resolve()
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

print("Using project root:", PROJECT_ROOT)

# ------------------------
# Device
# ------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ------------------------
# Imports after path fix
# ------------------------
from modules.data import DFATokenizer, get_mask_from_batch
from inference import LitParrot
from utils.vocoder.utils import AttrDict
from utils.vocoder.models import CodeGenerator
from utils.vocoder.dataset import MAX_WAV_VALUE
from utils.aligner.cleaners import (
    english_cleaners,
    nonenglish_cleaners,
    nonenglish_cleaners_no_transliteration
)

# ------------------------
# Paths
# ------------------------
symbols_path        = "runs/aligner/symbols.pkl"
TTE_checkpoint      = "runs/TTE/ckpt/parrot_model-step=11000-val_total_loss_step=0.00.ckpt"
vocoder_checkpoint  = "runs/vocoder/checkpoints/g_00750000"
vocoder_config_path = "utils/vocoder/config.json"
TTE_config_path     = "utils/TTE/TTE_config.yaml"
output_dir          = "runs/vocoder/generations_tte"
os.makedirs(output_dir, exist_ok=True)

# ------------------------
# Speaker mapping
# ------------------------
SPEAKER_MAP = {
    'bho_f': 0, 'bho_m': 1,
    'en_f':  2, 'en_m':  3,
    'gu_f':  4, 'gu_m':  5,
    'hi_f':  6, 'hi_m':  7,
    'kn_f':  8, 'kn_m':  9
}

# ------------------------
# Load symbols
# ------------------------
with open(symbols_path, "rb") as f:
    symbols = pickle.load(f)

idx_to_token = {i: s for i, s in enumerate(symbols, start=1)}
token_to_idx = {s: i for i, s in idx_to_token.items()}

# ------------------------
# Load TTE config
# ------------------------
with open(TTE_config_path, "r") as f:
    data_config = yaml.safe_load(f)

# ------------------------
# Load TTE model (use model.infer — NOT model.forward)
# ------------------------
print("Loading TTE model...")
tte_model = LitParrot.load_from_checkpoint(TTE_checkpoint)
tte_model = tte_model.to(device)
tte_model.eval()
print("TTE model loaded ✅")

# ------------------------
# Load tokenizer
# ------------------------
tokenizer = DFATokenizer(Path(data_config["path"]["alignment_path"]))

# ------------------------
# Load Vocoder
# ------------------------
print("Loading Vocoder...")
with open(vocoder_config_path) as f:
    h = AttrDict(json.load(f))

vocoder = CodeGenerator(h).to(device)
state_dict = torch.load(vocoder_checkpoint, map_location=device)
vocoder.load_state_dict(state_dict["generator"])
vocoder.eval()
print("Vocoder loaded ✅")


# ============================================================
# MAIN INFERENCE FUNCTION  (reusable in backend too)
# ============================================================
def text_to_speech(text: str, speaker: str = "hi_f", transliteration: bool = False) -> dict:
    """
    Convert text to speech using Parrot TTS.

    Args:
        text           : Input text (any supported language)
        speaker        : Speaker key from SPEAKER_MAP (e.g. 'hi_f', 'en_m')
        transliteration: If True, uses transliterated cleaners for non-English

    Returns:
        dict with 'audio' (np.float32 array) and 'sample_rate' (int)
    """

    # --- Language detection & text cleaning ---
    lang = detect(text)
    if lang == 'en':
        cleaned = english_cleaners(text)
    elif transliteration:
        cleaned = nonenglish_cleaners(text)
    else:
        cleaned = nonenglish_cleaners_no_transliteration(text)

    # --- Text → characters → token ids ---
    characters = [c for c in cleaned if c in token_to_idx]
    characters = ['sil' if ch == ' ' else ch for ch in characters]
    print(f"Characters: {characters}")

    phones = tokenizer.tokenize(" ".join(characters).split(' '))

    phones_tensor = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(phones, dtype=torch.long)],
        batch_first=True,
        padding_value=tokenizer.pad_idx
    )

    batch = {
        'ids': 'random',
        'speaker': torch.tensor([0], dtype=torch.long),
        'phones': phones_tensor,
        'codes': torch.nn.utils.rnn.pad_sequence(
            [torch.tensor([1], dtype=torch.long)],
            batch_first=True,
            padding_value=data_config["preprocess"]["hubert_codes"]
        ),
        'duration': torch.nn.utils.rnn.pad_sequence(
            [torch.tensor([1], dtype=torch.long)],
            batch_first=True
        ),
        'src_mask': get_mask_from_batch(phones_tensor, tokenizer.pad_idx)
    }

    # Move tensors to device
    batch = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }

    # --- TTE: phones → HuBERT codes ---
    with torch.no_grad():
        codes_str = ' '.join(map(str, tte_model.infer(batch)[0]))

    # --- Vocoder: HuBERT codes → waveform ---
    spkr_id = SPEAKER_MAP.get(speaker, 6)  # default: hi_f
    voc_input = {
        'code': torch.tensor(
            np.array([int(n) for n in codes_str.split()])
        ).unsqueeze(0).to(device),
        'spkr': torch.tensor([spkr_id]).unsqueeze(0).to(device)
    }

    with torch.no_grad():
        y_g_hat = vocoder(**voc_input)
        if isinstance(y_g_hat, tuple):
            y_g_hat = y_g_hat[0]

    audio = y_g_hat.squeeze() * MAX_WAV_VALUE
    audio = audio.detach().cpu().numpy().astype('int16')
    audio = librosa.util.normalize(audio.astype(np.float32))

    return {"audio": audio, "sample_rate": h.sampling_rate}


# ============================================================
# STANDALONE RUN  —  python infer.py
# ============================================================
if __name__ == "__main__":
    test_text = """
    पैरट टीटीएस एक रिसर्च बेस्ड टेक्स्ट टू स्पीच सिस्टम है।
    यह HuBERT डिस्क्रीट स्पीच यूनिट्स का इस्तेमाल करता है।
    """

    for speaker_name in SPEAKER_MAP.keys():
        print(f"\n🔊 Generating for speaker: {speaker_name}")
        result = text_to_speech(test_text, speaker=speaker_name)
        out_path = os.path.join(output_dir, f"result_{speaker_name}.wav")
        write(out_path, result["sample_rate"], result["audio"])
        print(f"Saved: {out_path} ✅")