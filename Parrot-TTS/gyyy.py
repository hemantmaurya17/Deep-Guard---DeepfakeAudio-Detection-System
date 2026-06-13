import os
import sys
import torch
import yaml
import json
import pickle
import numpy as np
from pathlib import Path
from scipy.io.wavfile import write

# ------------------------
# Fix project path
# ------------------------

PROJECT_ROOT = Path(__file__).parent.resolve()
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

device = torch.device("cpu")
print("Using device:", device)

# ------------------------
# Imports
# ------------------------

from modules.data import DFATokenizer, get_mask_from_batch
from inference import LitParrot
from utils.vocoder.utils import AttrDict
from utils.vocoder.models import CodeGenerator
from utils.aligner.cleaners import english_cleaners

# ------------------------
# Load symbols
# ------------------------

with open("runs/aligner/symbols.pkl", "rb") as f:
    symbols = pickle.load(f)

idx_to_token = {i: s for i, s in enumerate(symbols, start=1)}
token_to_idx = {s: i for i, s in idx_to_token.items()}

# ------------------------
# Load tokenizer
# ------------------------

tokenizer = DFATokenizer(Path("runs/aligner"))

# ------------------------
# Load TTE model
# ------------------------

tte_ckpt = "runs/TTE/ckpt/parrot_model-step=11000-val_total_loss_step=0.00.ckpt"

with open("utils/TTE/TTE_config.yaml") as f:
    config = yaml.safe_load(f)

tte_model = LitParrot.load_from_checkpoint(tte_ckpt, config=config)

tte_model.to(device)
tte_model.eval()

print("TTE model loaded")

# ------------------------
# Load Vocoder
# ------------------------

vocoder_ckpt = "runs/vocoder/checkpoints/g_00750000"

with open("utils/vocoder/config.json") as f:
    vocoder_config = AttrDict(json.load(f))

vocoder = CodeGenerator(vocoder_config)

state_dict = torch.load(vocoder_ckpt, map_location=device)

vocoder.load_state_dict(state_dict["generator"])

vocoder.to(device)
vocoder.eval()

print("Vocoder loaded")

# ------------------------
# TEXT INPUT
# ------------------------

text = """
Parrot TTS ek research based text to speech system hai.
Yeh HuBERT discrete speech units ka use karta hai.
Phir HiFi GAN vocoder natural sounding audio generate karta hai.
"""

# ------------------------
# TEXT CLEANING
# ------------------------

cleaned_text = english_cleaners(text)

# convert text to characters
characters = [c for c in cleaned_text if c in token_to_idx]

characters = ['sil' if char == ' ' else char for char in characters]

# ------------------------
# TOKENIZE
# ------------------------

phones = tokenizer.tokenize(" ".join(characters).split(' '))

phones = torch.LongTensor(phones).unsqueeze(0).to(device)

# create mask
mask = get_mask_from_batch(phones, 0)

# ------------------------
# TOKENS → UNITS
# ------------------------

with torch.no_grad():

    outputs = tte_model(phones, mask)

units = outputs[0]

# ------------------------
# UNITS → AUDIO
# ------------------------

with torch.no_grad():

    audio = vocoder(units)

audio = audio.squeeze().cpu().numpy()

audio = (audio * 32768).astype(np.int16)

# ------------------------
# SAVE AUDIO
# ------------------------

output_path = "output.wav"

write(output_path, 16000, audio)

print("Audio saved as:", output_path)