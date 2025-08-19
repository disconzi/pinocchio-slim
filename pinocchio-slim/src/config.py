import os
from dotenv import load_dotenv
import torch

load_dotenv()

class Settings:
    PYANNOTE_AUTH_TOKEN = os.getenv("PYANNOTE_AUTH_TOKEN")
    AUDIO_DIR = os.getenv("AUDIO_DIR", "./data/audio")
    ORIGINALS_DIR = os.getenv("ORIGINALS_DIR", "./data/originals")
    TRANSCRIPT_DIR = os.getenv("TRANSCRIPT_DIR", "./data/transcripts")
    QUEUE_PATH = os.getenv("QUEUE_PATH", "./data/queue.json")
    
    # Create directories
    os.makedirs(AUDIO_DIR, exist_ok=True)
    os.makedirs(ORIGINALS_DIR, exist_ok=True)
    os.makedirs(TRANSCRIPT_DIR, exist_ok=True)
    
    # Hardware acceleration
    TORCH_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    TORCH_DEVICE_INDEX = 0  # or whichever GPU index you want
    TORCH_FLOAT = "fp16" if TORCH_DEVICE == "cuda" else "fp32"

settings = Settings()