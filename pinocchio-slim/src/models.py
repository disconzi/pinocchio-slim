import torch
import whisper
from whisper import available_models
from pyannote.audio import Pipeline
import gc
import logging
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal, Optional
import os

logger = logging.getLogger(__name__)

# Updated with latest Whisper models
WhisperSize = Literal[
    "tiny", "tiny.en",
    "base", "base.en",
    "small", "small.en",
    "medium", "medium.en",
    "large-v1", "large-v2", "large-v3", "large",
    "large-v3-turbo", "turbo",
    "distil-large-v3", "distil-medium.en"
]

class ModelManager:
    def __init__(self):
        self.whisper_models = {}
        self.diarization_pipeline = None
    
    def get_whisper_model(self, model_size: str = "large-v3") -> whisper.Whisper:
        """Load Whisper model with fallback strategy."""
        available = available_models()
        
        # Model selection with fallbacks
        if model_size not in available:
            logger.warning(f"Model '{model_size}' not available. Available models: {available}")
            
            # Try similar model variants
            fallbacks = {
                "large-v3-turbo": "large-v3",
                "turbo": "large-v3",
                "distil-large-v3": "large-v3",
                "distil-medium.en": "medium.en"
            }
            
            if model_size in fallbacks:
                fallback = fallbacks[model_size]
                if fallback in available:
                    logger.info(f"Using fallback model: {fallback}")
                    model_size = fallback
                else:
                    model_size = "large" if "large" in available else available[-1]
            else:
                model_size = "large" if "large" in available else available[-1]
            
            logger.info(f"Using model: {model_size}")

        # Load model if not cached
        if model_size not in self.whisper_models:
            logger.info(f"Loading Whisper model '{model_size}'")
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            
            try:
                model = whisper.load_model(model_size, device=device)
                self.whisper_models[model_size] = model
            except Exception as e:
                logger.error(f"Failed to load model {model_size}: {e}")
                raise RuntimeError(f"Model loading failed: {e}") from e
        
        return self.whisper_models[model_size]
    
    def get_diarization_pipeline(self, use_auth_token: Optional[str] = None) -> Pipeline:
        """Load diarization pipeline with proper authentication."""
        if self.diarization_pipeline is None:
            logger.info("Loading Pyannote diarization pipeline")
            
            # Token handling
            token = use_auth_token or os.getenv("PYANNOTE_AUTH_TOKEN")
            if not token:
                logger.error("Pyannote auth token missing.")
                raise ValueError("Pyannote auth token required. Set PYANNOTE_AUTH_TOKEN environment variable.")
            
            # Device selection
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            
            try:
                self.diarization_pipeline = Pipeline.from_pretrained(
                    "pyannote/speaker-diarization-3.1",
                    use_auth_token=token
                ).to(device)
                
                # Configuration tweaks
                if hasattr(self.diarization_pipeline, "segmentation") and hasattr(self.diarization_pipeline.segmentation, "threshold"):
                    self.diarization_pipeline.segmentation.threshold = 0.25
            except Exception as e:
                logger.error(f"Failed to load diarization pipeline: {e}")
                raise RuntimeError(f"Pipeline loading failed: {e}") from e
        
        return self.diarization_pipeline
    
    def clear_cache(self):
        """Clear model cache and free GPU memory."""
        logger.info("Clearing model cache")
        self.whisper_models = {}
        self.diarization_pipeline = None
        gc.collect()
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info("Freed GPU memory")

class TranscribeParams(BaseModel):
    model_config = ConfigDict(protected_namespaces=(), populate_by_name=True)
    whisper_size: WhisperSize = Field("large-v3", alias="model_size", description="Whisper model name")
    language: str = "es"
    vad_threshold: float = 0.8
    beam_size: int = 7
    beam_quantity: int = 7
    min_speakers: int = 2
    max_speakers: int = 3
    noise_reduce: bool = False
    gain_dB: float = 0.0
    compression: bool = True
    whisper_temp: float = 0.1
    automatic_gain_control: bool = True

# Global model manager instance
model_manager = ModelManager()