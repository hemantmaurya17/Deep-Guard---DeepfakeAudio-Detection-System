#!/bin/bash
# ================================================
#  Speaker Verification Backend — Start Script
#  Usage: bash start.sh
# ================================================

echo ""
echo "╔══════════════════════════════════════╗"
echo "║   Speaker Verification Backend       ║"
echo "║   Port: 8003  |  Env: speaker_env    ║"
echo "╚══════════════════════════════════════╝"
echo ""

# Conda init
source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null || \
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null

# Activate env
conda activate speaker_env

# Go to project folder
cd "$(dirname "$0")"

# Check real_samples folder
if [ ! -d "real_samples" ]; then
    echo "[WARN] real_samples/ folder nahi mila. Bana raha hun..."
    mkdir real_samples
fi

# Install missing deps (first time only)
echo "[INFO] Dependencies check kar raha hun..."
pip install fastapi uvicorn python-multipart librosa --quiet

# Start server
echo "[INFO] Server start ho raha hai..."
echo "[INFO] API: http://localhost:8003"
echo "[INFO] Docs: http://localhost:8003/docs"
echo ""
uvicorn backend:app --host 0.0.0.0 --port 8003 --reload