import torch, glob
from maha_tts import load_models, infer_tts
from scipy.io.wavfile import write

# GPU use
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Using:", device)

# Model load
diff_model, ts_model, vocoder, diffuser = load_models('Smolie-en', device)

# Text
text = "Hello Hemant, fresh setup successful!"

# Speaker
ref_clips = glob.glob('infer_ref_wavs/2272_152282_000019_000001/*.wav')

# Generate
audio, sr = infer_tts(text, ref_clips, diffuser, diff_model, ts_model, vocoder)

# Save
write('output.wav', sr, audio)

print("🔥 Audio generated")
