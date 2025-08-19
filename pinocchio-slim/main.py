from datetime import datetime
import uuid
from fastapi import FastAPI, BackgroundTasks, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import os
import logging
import time
import json
import torch
import io
from logging import StreamHandler

from src.config import settings
from src.diarization import router as diarization_router, diarization_transcribe
from src.models import model_manager
from src.logging_setup import setup_logging
from src.queue import router as queue_router

# Setup logging
setup_logging()
logger = logging.getLogger(__name__)

# In-memory progress store
progress_store = {}

app = FastAPI(
    title="SA Pinocchio Transcription API",
    description="Advanced audio diarization and transcription service",
    version="1.2.0"
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(diarization_router)
app.include_router(queue_router)

# Serve static files
app.mount("/audio", StaticFiles(directory=settings.AUDIO_DIR), name="audio")
app.mount("/originals", StaticFiles(directory=settings.ORIGINALS_DIR), name="originals")
app.mount("/transcripts", StaticFiles(directory=settings.TRANSCRIPT_DIR), name="transcripts")

@app.get("/")
def health_check():
    """Service health check endpoint."""
    logger.info("Health check request")
    return {
        "status": "active",
        "version": app.version,
        "optimized_for": "Chilean Spanish",
        "timestamp": datetime.utcnow().isoformat()
    }

@app.on_event("startup")
async def preload_models():
    """Preload essential models on startup."""
    logger.info("Starting model preload")
    start_time = time.time()
    
    try:
        # Preload diarization pipeline
        model_manager.get_diarization_pipeline(settings.PYANNOTE_AUTH_TOKEN)
        
        # Preload small Whisper model
        model_manager.get_whisper_model("small")
        
        logger.info(f"Model preload completed in {time.time()-start_time:.2f}s")
    except Exception as e:
        logger.error(f"Model preload failed: {e}")
        raise RuntimeError("Critical service initialization failed") from e

@app.post("/api/diarization/transcribe")
async def api_transcribe(
    audio: UploadFile,
    background_tasks: BackgroundTasks,
    language: str = Form("es-CL"),
    model_size: str = Form("medium"),
    min_speakers: int = Form(1),
    max_speakers: int = Form(2),
    vad_threshold: float = Form(0.75),
    remove_silence: bool = Form(True),
    silence_th: float = Form(-50),
    min_silence_len: int = Form(500),
    noise_reduce: bool = Form(False),
    reduction_db: int = Form(14),
    voice_enhance: bool = Form(True),
    apply_gain: bool = Form(True),
    target_lufs: float = Form(-16),
    word_timestamps: bool = Form(True),
    beam_size: int = Form(8),
    best_of: int = Form(8),
    temperature: float = Form(0.1),
    temp_increment: float = Form(0.2),
    compression_ratio_th: float = Form(2.4),
    logprob_th: float = Form(-1),
    no_speech_th: float = Form(0.6),
    length_penalty: float = Form(1),
    patience: float = Form(None),
    condition_prev_text: bool = Form(True),
    initial_prompt: str = Form("dialogo entre leandor passageiro e latam employee"),
):
    """Initiate audio transcription process."""
    job_id = str(uuid.uuid4())
    progress_store[job_id] = {
        "status": "started",
        "current": 0,
        "total": None,
        "eta": None,
        "segments": [],
        "error": None,
        "start_time": time.time(),
        "file_name": audio.filename
    }
    
    try:
        # Save uploaded file
        os.makedirs(settings.ORIGINALS_DIR, exist_ok=True)
        audio_path = os.path.join(settings.ORIGINALS_DIR, f"{job_id}_{audio.filename}")
        
        with open(audio_path, "wb") as f:
            content = await audio.read()
            f.write(content)
            logger.info(f"Saved upload: {audio_path} ({len(content)} bytes)")
        
        # Start background task
        background_tasks.add_task(
            run_transcription_job,
            audio_path,
            job_id,
            language,
            model_size,
            min_speakers,
            max_speakers,
            vad_threshold,
            remove_silence,
            silence_th,
            min_silence_len,
            noise_reduce,
            reduction_db,
            voice_enhance,
            apply_gain,
            target_lufs,
            word_timestamps,
            beam_size,
            best_of,
            temperature,
            temp_increment,
            compression_ratio_th,
            logprob_th,
            no_speech_th,
            length_penalty,
            patience,
            condition_prev_text,
            initial_prompt,
        )
        
        return {"job_id": job_id, "status": "started"}
    
    except Exception as e:
        logger.error(f"Transcription initiation failed: {e}")
        progress_store[job_id]["status"] = "error"
        progress_store[job_id]["error"] = str(e)
        raise HTTPException(500, "Transcription initialization failed") from e

# --- Utility to attach per-job log capture ---
class JobLogHandler(StreamHandler):
    def __init__(self, job_id, buffer):
        super().__init__(buffer)
        self.job_id = job_id

def run_transcription_job(
    audio_path, job_id, language, model_size, min_speakers, max_speakers, vad_threshold,
    remove_silence, silence_th, min_silence_len, noise_reduce, reduction_db, voice_enhance,
    apply_gain, target_lufs, word_timestamps, beam_size, best_of, temperature, temp_increment,
    compression_ratio_th, logprob_th, no_speech_th, length_penalty, patience, condition_prev_text,
    initial_prompt
):
    """Background task for audio transcription."""
    # Buffer to capture logs
    log_buffer = io.StringIO()
    job_handler = JobLogHandler(job_id, log_buffer)
    job_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s"))
    logging.getLogger().addHandler(job_handler)

    try:
        start_time = time.time()
        progress = progress_store[job_id]

        def progress_callback(current, total):
            elapsed = time.time() - start_time
            eta = int((elapsed / current) * (total - current)) if current > 0 else 0
            progress.update({
                "current": current,
                "total": total,
                "eta": eta,
                "status": "processing"
            })

        # Run transcription
        diarization_result = diarization_transcribe(
            audio_path=audio_path,
            language=language,
            model_size=model_size,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            vad_threshold=vad_threshold,
            remove_silence=remove_silence,
            silence_th=silence_th,
            min_silence_len=min_silence_len,
            noise_reduce=noise_reduce,
            reduction_db=reduction_db,
            voice_enhance=voice_enhance,
            apply_gain=apply_gain,
            target_lufs=target_lufs,
            word_timestamps=word_timestamps,
            beam_size=beam_size,
            best_of=best_of,
            temperature=temperature,
            temp_increment=temp_increment,
            compression_ratio_th=compression_ratio_th,
            logprob_th=logprob_th,
            no_speech_th=no_speech_th,
            length_penalty=length_penalty,
            patience=patience,
            condition_prev_text=condition_prev_text,
            initial_prompt=initial_prompt,
            progress_callback=progress_callback,
        )

        # Save structured run data (segments + metadata)
        progress.update({
            "status": "completed",
            "segments": diarization_result.get("segments", []),
            "eta": 0,
            "completion_time": time.time(),
        })

        # --- SAVE LOGS ---
        os.makedirs(SAVED_RUNS_DIR, exist_ok=True)
        log_path = os.path.join(SAVED_RUNS_DIR, f"{job_id}.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(log_buffer.getvalue())

        # Save run JSON with pointer to logs
        run_data = {
            "job_id": job_id,
            "file_name": progress["file_name"],
            "segments": diarization_result.get("segments", []),
            "metadata": {
                "start_time": progress["start_time"],
                "completion_time": progress["completion_time"],
                "duration_sec": progress["completion_time"] - progress["start_time"],
            },
            "log_file": log_path,
        }
        save_path = os.path.join(SAVED_RUNS_DIR, f"{job_id}.json")
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(run_data, f, ensure_ascii=False, indent=2)

        # Cleanup
        try:
            if os.path.exists(audio_path):
                os.remove(audio_path)
        except Exception as e:
            logger.warning(f"Failed to clean up file {audio_path}: {e}")

    except Exception as e:
        logger.exception(f"Transcription job {job_id} failed")
        progress_store[job_id].update({"status": "error", "error": str(e)})

    finally:
        # Always clear cache
        try:
            model_manager.clear_cache()
        except Exception as e:
            logger.warning(f"Model cache clearance failed: {e}")
        logging.getLogger().removeHandler(job_handler)
        log_buffer.close()


@app.post("/api/savedruns")
async def save_run(run: dict):
    """Save transcription results for future reference."""
    try:
        run_id = run.get("job_id") or str(uuid.uuid4())
        save_path = os.path.join(SAVED_RUNS_DIR, f"{run_id}.json")
        
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(run, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved run: {run_id}")
        return {"status": "saved", "run_id": run_id}
    
    except Exception as e:
        logger.error(f"Run save failed: {e}")
        raise HTTPException(500, "Run save failed") from e

@app.get("/api/savedruns")
async def list_saved_runs():
    """List all saved transcription runs."""
    try:
        runs = []
        for fname in os.listdir(SAVED_RUNS_DIR):
            if fname.endswith(".json"):
                path = os.path.join(SAVED_RUNS_DIR, fname)
                with open(path, "r", encoding="utf-8") as f:
                    runs.append({
                        "id": fname.replace(".json", ""),
                        "data": json.load(f),
                        "modified": os.path.getmtime(path)
                    })
        return runs
    except Exception as e:
        logger.error(f"Failed to list saved runs: {e}")
        raise HTTPException(500, "Run retrieval failed") from e
    
    
##Changes 19th_AUg_5:42pm


# GPU status endpoint
@app.get("/api/system/gpu")
def gpu_status():
    """Get GPU utilization information."""
    try:
        if torch.cuda.is_available():
            return {
                "available": True,
                "device_count": torch.cuda.device_count(),
                "current_device": torch.cuda.current_device(),
                "device_name": torch.cuda.get_device_name(0),
                "memory_allocated": torch.cuda.memory_allocated(),
                "memory_reserved": torch.cuda.memory_reserved(),
                "utilization": torch.cuda.utilization()
            }
        return {"available": False}
    except Exception as e:
        logger.error(f"GPU status check failed: {e}")
        return {"available": False, "error": str(e)}

# Model management endpoint
@app.post("/api/models/clear_cache")
def clear_model_cache():
    """Clear loaded models from memory."""
    try:
        model_manager.clear_cache()
        return {"status": "cache_cleared"}
    except Exception as e:
        logger.error(f"Cache clearance failed: {e}")
        raise HTTPException(500, "Cache clearance failed") from e

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8000,
        log_config={
            "version": 1,
            "formatters": {
                "default": {
                    "format": "%(asctime)s - %(levelname)s - %(message)s"
                }
            },
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "formatter": "default"
                }
            },
            "loggers": {
                "uvicorn": {"handlers": ["console"], "level": "INFO"},
                "src": {"handlers": ["console"], "level": "DEBUG"}
            }
        }
    )