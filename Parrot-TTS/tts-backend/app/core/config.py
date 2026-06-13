# app/core/config.py

from pathlib import Path

# ── Project Root ──
# Ye path Parrot-TTS folder ka hoga
PARROT_ROOT = Path(__file__).resolve().parents[3]  # /Desktop/Parrot-TTS

# ── Model Paths ──
SYMBOLS_PATH       = PARROT_ROOT / "runs/aligner/symbols.pkl"
TTE_CHECKPOINT     = PARROT_ROOT / "runs/TTE/ckpt/parrot_model-step=11000-val_total_loss_step=0.00.ckpt"
VOCODER_CHECKPOINT = PARROT_ROOT / "runs/vocoder/checkpoints/g_00750000"
VOCODER_CONFIG     = PARROT_ROOT / "utils/vocoder/config.json"
TTE_CONFIG         = PARROT_ROOT / "utils/TTE/TTE_config.yaml"
OUTPUT_DIR         = PARROT_ROOT / "runs/vocoder/generations_tte"

# ── Speaker Map ──
SPEAKER_MAP = {
    "bho_f": 0, "bho_m": 1,
    "en_f":  2, "en_m":  3,
    "gu_f":  4, "gu_m":  5,
    "hi_f":  6, "hi_m":  7,
    "kn_f":  8, "kn_m":  9,
}

# ── Frontend Speaker → Parrot Speaker Mapping ──
FRONTEND_SPEAKER_MAP = {
    "female_1": "hi_f",
    "female_2": "gu_f",
    "male_1":   "hi_m",
    "male_2":   "en_m",
    "neutral":  "hi_f",
    "p225":     "en_f",
    "p226":     "en_m",
    "p227":     "en_f",
    "p228":     "en_m",
}
