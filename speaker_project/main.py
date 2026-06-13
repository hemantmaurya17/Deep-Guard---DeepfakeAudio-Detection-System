from speechbrain.inference import SpeakerRecognition
import os

# Load pretrained model (ECAPA-TDNN)
model = SpeakerRecognition.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models"
)

# Folder jisme tumhari real voice ke multiple samples hain
real_folder = "real_sample"

# Test file (ye check karna hai)
test_file = "hemant2.wav"

scores = []

# Loop through all real samples
for file in os.listdir(real_folder):
    ref_file = os.path.join(real_folder, file)

    score, _ = model.verify_files(ref_file, test_file)
    scores.append(float(score))

    print(f"{file} vs test → Score: {float(score):.3f}")

# Average score
avg_score = sum(scores) / len(scores)

print("\n===== FINAL RESULT =====")
print("Average Similarity Score:", round(avg_score, 3))

# Better decision logic
if avg_score > 0.70:
    print("✅ Same Speaker (Real)")
elif avg_score > 0.55:
    print("⚠️ Similar but not exact (Possible Deepfake / Variation)")
else:
    print("❌ Different Speaker / Deepfake")