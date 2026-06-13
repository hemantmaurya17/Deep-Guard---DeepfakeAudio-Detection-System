
"""
ParrotTTS — FastAPI Backend
Run: uvicorn main:app --host 0.0.0.0 --port 8001 --reload
"""
import os, sys, io, uuid, logging, torch, yaml, json
import numpy as np
from pathlib import Path
from scipy.io.wavfile import write as wav_write
from fastapi import FastAPI, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.resolve()
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

TTE_CKPT     = PROJECT_ROOT / "runs/TTE/ckpt/parrot_model-step=11000-val_total_loss_step=0.00.ckpt"
TTE_CONFIG   = PROJECT_ROOT / "utils/TTE/TTE_config.yaml"
VOCODER_CKPT = PROJECT_ROOT / "runs/vocoder/checkpoints/g_00750000"
VOCODER_CFG  = PROJECT_ROOT / "utils/vocoder/config.json"
ALIGNER_DIR  = PROJECT_ROOT / "runs/aligner"
OUTPUT_DIR   = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

device = torch.device("cpu")

from modules.data import DFATokenizer, get_mask_from_batch
from inference import LitParrot
from utils.vocoder.utils import AttrDict
from utils.vocoder.models import CodeGenerator

app = FastAPI(title="ParrotTTS API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_tokenizer = None
_tte_model = None
_vocoder   = None

def load_models():
    global _tokenizer, _tte_model, _vocoder
    if _tokenizer is None:
        log.info("Loading DFATokenizer...")
        _tokenizer = DFATokenizer(ALIGNER_DIR)
    if _tte_model is None:
        log.info("Loading TTE model...")
        with open(TTE_CONFIG) as f:
            config = yaml.safe_load(f)
        _tte_model = LitParrot.load_from_checkpoint(str(TTE_CKPT), config=config)
        _tte_model.to(device)
        _tte_model.eval()
    if _vocoder is None:
        log.info("Loading Vocoder...")
        with open(VOCODER_CFG) as f:
            vocoder_config = AttrDict(json.load(f))
        _vocoder = CodeGenerator(vocoder_config)
        state_dict = torch.load(str(VOCODER_CKPT), map_location=device)
        _vocoder.load_state_dict(state_dict["generator"])
        _vocoder.to(device)
        _vocoder.eval()

def synthesize_parrot(text: str) -> bytes:
    load_models()
    tokens = _tokenizer.text_to_sequence(text)
    tokens = torch.LongTensor(tokens).unsqueeze(0).to(device)
    mask   = get_mask_from_batch(tokens)
    with torch.no_grad():
        outputs = _tte_model(tokens, mask)
    units = outputs[0]
    with torch.no_grad():
        audio = _vocoder(units)
    audio = audio.squeeze().cpu().numpy()
    audio = (audio * 32768).astype(np.int16)
    buf = io.BytesIO()
    wav_write(buf, 16000, audio)
    buf.seek(0)
    return buf.read()

@app.get("/health")
def health():
    return {"status": "ok", "service": "ParrotTTS API", "port": 8001}

@app.post("/api/tts/synthesize")
async def synthesize(
    text:        str   = Form(...),
    engine:      str   = Form("parrot"),
    language:    str   = Form("en"),
    speaker:     str   = Form("p225"),
    speed:       float = Form(1.0),
    pitch:       int   = Form(0),
    energy:      float = Form(1.0),
    sample_rate: int   = Form(22050),
    format:      str   = Form("wav"),
):
    if not text or not text.strip():
        raise HTTPException(400, "Text cannot be empty.")
    if len(text) > 2000:
        raise HTTPException(400, "Text exceeds 2000 character limit.")
    log.info(f"Synthesize | chars={len(text)}")
    try:
        audio_bytes = synthesize_parrot(text.strip())
    except Exception as e:
        log.error(f"Synthesis failed: {e}")
        raise HTTPException(500, f"Synthesis error: {str(e)}")
    filename = f"parrot_{uuid.uuid4().hex[:8]}.wav"
    return StreamingResponse(
        io.BytesIO(audio_bytes),
        media_type="audio/wav",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )
