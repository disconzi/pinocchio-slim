# pinocchio-slim

Pinocchio-Slim Template
A streamlined template for Audio AI pipelines (Diarization, Transcription) with LLM post-processing.

Core Stack
OS: Ubuntu 22.04
Python: 3.11
CUDA: 12.8.1
PyTorch: 2.8.0
CuDNN: Included
Pre-installed System Packages
ffmpeg
libsndfile1
First-Time Setup (Inside VS Code)
Open a terminal.
Create & activate the virtual env: python -m venv venv && source venv/bin/activate
Install core packages: pip install faster-whisper pyannote.audio transformers ffmpeg-python
Persistent Storage
A 100GB network volume is attached to /workspace.
Use this for your code, models, and data.
Set HF_HOME=/workspace/.cache/huggingface to cache models on the volume.
