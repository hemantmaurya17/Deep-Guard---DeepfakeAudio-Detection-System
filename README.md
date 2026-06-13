# 🔍 DeepGuard — Deepfake Audio Detection System

> **Module 3 of VoiceAI Research Platform**  
> Detect whether an audio clip is a **genuine human voice** or **AI-generated deepfake** using two complementary AI models.

---

## 📌 About The Project

With the rapid rise of AI voice cloning tools like XTTS v2, Bark, ParrotTTS, and MahaTTS — deepfake audio has become a serious threat for political manipulation, financial fraud, and legal evidence tampering.

**DeepGuard** is a web-based forensic tool that analyzes uploaded audio and gives a full forensic report using two models:

| Model | Type | Port |
|---|---|---|
| ECAPA-TDNN (SpeechBrain) | Deep Learning — Speaker Verification | 8003 |
| MFCC + GMM | Classical ML — Feature-based Detection | 8004 |

---

## 🎯 Features

- 🎤 **Speaker Verification** — ECAPA-TDNN with 192-dim speaker embeddings
- 📊 **MFCC + GMM** — Fast, GPU-free detection using log-likelihood scoring
- 📈 **4 Visual Charts** — Bar, Gauge, Threshold Line, Radar
- 🧾 **Full Forensic Report** — 9 signal metrics + probability bars
- ⬇️ **JSON Export** — Download report as evidence
- 🔴 **Live API Status** — Real-time backend health check
- 🖥️ **Government of India themed UI** — Professional frontend

---

## 🏗️ Project Structure

```
Deep-Guard---DeepfakeAudio-Detection-System/
│
├── frontend/
│   ├── index.html          # Main web page
│   ├── style.css           # Government theme styling
│   └── app.js              # Frontend logic + charts
│
├── backend/
│   ├── backend.py          # Speaker Verification API (Port 8003)
│   └── backend_mfcc.py     # MFCC+GMM API (Port 8004)
│
├── real_samples/           # Reference voice WAV files
├── pretrained_models/      # SpeechBrain ECAPA-TDNN weights
├── Database/
│   ├── real/               # 20 real audio training files
│   └── fake/               # 29 fake audio training files
├── gmm_real.pkl            # Trained real voice GMM model
├── gmm_fake.pkl            # Trained fake voice GMM model
├── start_all.sh            # One-click start script
├── stop_all.sh             # Stop all servers
└── requirements.txt        # Python dependencies
```

---

## ⚙️ How It Works

### Model 1 — Speaker Verification (ECAPA-TDNN)

```
Reference Audio  ──┐
                   ├──► ECAPA-TDNN ──► 192-dim Embedding ──► Cosine Similarity ──► Score
Test Audio       ──┘
```

| Score | Decision |
|---|---|
| Above 0.70 | ✅ GENUINE VOICE |
| 0.55 – 0.70 | ⚠️ SUSPICIOUS |
| Below 0.55 | 🚨 DEEPFAKE DETECTED |

### Model 2 — MFCC + GMM

```
Audio ──► MFCC Features (n=20) ──► GMM Real Score  ──┐
                                 └► GMM Fake Score  ──┴──► Higher Score Wins
```

---

## 🧪 Test Results

| Test Audio | Reference | Score | Result |
|---|---|---|---|
| modirealout.wav (Real PM Modi) | modirealout.wav | **0.803** | ✅ GENUINE VOICE |
| clean.wav (AI Generated Modi) | modirealout.wav | **0.374** | 🚨 DEEPFAKE DETECTED |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10
- Conda
- Two separate conda environments:
  - `speaker_env` — for Speaker Verification
  - `audio_ml` — for MFCC+GMM

### Installation

**Clone the repository:**
```bash
git clone https://github.com/hemantmaurya17/Deep-Guard---DeepfakeAudio-Detection-System.git
cd Deep-Guard---DeepfakeAudio-Detection-System
```

**Install Speaker Verification dependencies:**
```bash
conda activate speaker_env
pip install fastapi uvicorn python-multipart speechbrain librosa numpy
```

**Install MFCC+GMM dependencies:**
```bash
conda activate audio_ml
pip install fastapi uvicorn python-multipart librosa numpy scikit-learn
```

---

## ▶️ Running the Project

### Option 1 — One Click (Recommended)
```bash
bash start_all.sh
```

### Option 2 — Manual

**Terminal 1 — Speaker Verification Backend:**
```bash
conda activate speaker_env
cd backend/
uvicorn backend:app --host 0.0.0.0 --port 8003 --reload
```

**Terminal 2 — MFCC+GMM Backend:**
```bash
conda activate audio_ml
cd backend/
uvicorn backend_mfcc:app --host 0.0.0.0 --port 8004 --reload
```

**Open Frontend:**
```
Open frontend/index.html in your browser
```

### Stop All Servers
```bash
bash stop_all.sh
```

---

## 🖥️ API Endpoints

### Speaker Verification (Port 8003)

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check server status |
| POST | `/api/verify` | Verify speaker — upload test audio + real samples |
| GET | `/api/samples` | List real_samples folder |

### MFCC + GMM (Port 8004)

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check server status |
| POST | `/api/detect` | Detect deepfake — upload audio file |

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Backend | Python, FastAPI, Uvicorn |
| AI Models | SpeechBrain (ECAPA-TDNN), Scikit-learn (GMM) |
| Audio Processing | Librosa, NumPy |
| Frontend | HTML, CSS, JavaScript, Chart.js |
| Environment | Conda, Linux |

---

## 📊 MFCC+GMM Training Data

| Category | Files | Source |
|---|---|---|
| Real Audio | 20 files | Hemant, Aman, Sanjay, Suraj |
| Fake Audio | 29 files | Parrot TTS generated |
| **Total** | **49 files** | Database/real + Database/fake |

---

## 🔮 Future Scope

- [ ] RawNet2 — End-to-end deep learning model
- [ ] AASIST — Graph Neural Network anti-spoofing
- [ ] Ensemble Voting — Combine all models for final decision
- [ ] Real-time phone call analysis
- [ ] Mobile application

---

## 👨‍💻 Developer

**Hemant Maurya**  
B.Tech CSE — IET, Dr. Shakuntala Misra National Rehabilitation University, Lucknow  
📧 hemantmaurya1708@gmail.com  
🔗 [GitHub](https://github.com/hemantmaurya17)

---

## 🤝 Team

| Name | Roll Number |
|---|---|
| Hemant Maurya | 238330217 |
| Saurabh Yadav | 238330223 |
| Abhishek Kr. Mishra | 238330210 |
| Saurabh Gupta | 238330222 |

---

## 📄 License

This project is for academic purposes — Final Year B.Tech Project 2025–2026.

---

> **Part of VoiceAI Research Platform** — Module 1: TTS Studio | Module 2: Voice Clone Studio | **Module 3: DeepGuard**
