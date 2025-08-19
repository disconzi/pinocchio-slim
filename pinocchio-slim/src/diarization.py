from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from pydub import AudioSegment
from pydub.exceptions import CouldntDecodeError
import tempfile
import os
import json
import time
import logging
import re
import torch
import numpy as np
import whisper
import warnings

from .models import model_manager
from .preprocessing import apply_audio_treatments
from .config import settings

warnings.filterwarnings("ignore", category=UserWarning)

router = APIRouter()
logger = logging.getLogger(__name__)

LANGUAGE_MAP = {
    "es-CL": "es",
    "es": "es",
    "en-US": "en",
    "en": "en",
    "pt": "pt",
    "pt-BR": "pt",
}

DEFAULT_CONFIG = {
    "language": "es-CL",
    "model_size": "large-v3-turbo",
    "min_speakers": 1,
    "max_speakers": 3,
    "vad_threshold": 0.75,
    "noise_reduce": True,
    "reduction_db": 14,
    "voice_enhance": True,
    "apply_gain": True,
    "target_lufs": -16.0,
    "remove_silence": True,
    "silence_thresh": -50,
    "min_silence_len": 400,
    "beam_size": 10,
    "best_of": 10,
    "whisper_temp": 0.1,
    "temperature_increment_on_fallback": 0.2,
    "compression_ratio_threshold": 2.4,
    "logprob_threshold": -1.0,
    "no_speech_threshold": 0.6,
    "condition_on_previous_text": True,
    "initial_prompt": None,
    "length_penalty": 1.0,
    "patience": None,
    "suppress_blank": True,
    "suppress_tokens": "-1",
    "word_timestamps": True,
    "keep_cache": True,
}

def post_process_chilean_spanish(text: str) -> str:
    """Apply Chilean Spanish specific post-processing."""
    replacements = {
        r'\bpal otro\b': "pa'l otro",
        r'\bpo\b': "po'",
        r'\bchiquillos\b': "cabros",
        r'\bweon\b': "weón",
        r'\bsi po\b': "sí poh",
        r'\bvo(s)?\b': "vo'",
        r'\bnaiden\b': "naidie",
        r'\bpaque\b': "pa' que",
        r'\bpal\b': "pa'l",
        r'\boh\b': "o",
        r'\bno po\b': "no poh",
    }
    
    # Apply replacements
    for pattern, replacement in replacements.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    
    # Capitalize sentences
    sentences = re.split(r'(?<=[.!?])\s+', text)
    text = ' '.join(sentence.capitalize() for sentence in sentences)
    
    return text

def _parse_suppress_tokens(suppress_tokens: str) -> list[int]:
    """Parse suppress_tokens parameter safely."""
    if not suppress_tokens or suppress_tokens.strip() == "-1":
        return [-1]
    
    try:
        return [int(x.strip()) for x in suppress_tokens.split(",") if x.strip()]
    except ValueError:
        logger.warning("Invalid suppress_tokens format, using default [-1]")
        return [-1]

def process_diarization_file(
    audio_path: str,
    language: str,
    model_size: str = "large-v3",
    min_speakers: int = 1,
    max_speakers: int = 2,
    vad_threshold: float = 0.25,
    noise_reduce: bool = True,
    reduction_db: int = 25,
    voice_enhance: bool = True,
    apply_gain: bool = True,
    target_lufs: float = -16.0,
    remove_silence: bool = True,
    silence_thresh: int = -45,
    min_silence_len: int = 250,
    beam_size: int = 5,
    best_of: int = 5,
    whisper_temp: float = 0.0,
    temperature_increment_on_fallback: float = 0.2,
    compression_ratio_threshold: float = 2.4,
    logprob_threshold: float = -1.0,
    no_speech_threshold: float = 0.6,
    condition_on_previous_text: bool = False,
    initial_prompt: str | None = None,
    length_penalty: float = 1.0,
    patience: float | None = None,
    suppress_blank: bool = True,
    suppress_tokens: str = "-1",
    word_timestamps: bool = False,
    keep_cache: bool = True,
    progress_callback: callable = None,  # <-- Add this line
):
    # ...existing code...
    """Core processing routine for diarization and transcription."""
    t_global = time.time()
    parsed_suppress_tokens = _parse_suppress_tokens(suppress_tokens)
    res_segments = []
    
    # Preprocess audio
    t_step = time.time()
    processed_path = apply_audio_treatments(audio_path, {
        "noise_reduce": noise_reduce,
        "reduction_db": reduction_db,
        "voice_enhance": voice_enhance,
        "apply_gain": apply_gain,
        "target_lufs": target_lufs,
        "remove_silence": remove_silence,
        "silence_thresh": silence_thresh,
        "min_silence_len": min_silence_len
    })
    preprocess_elapsed = time.time() - t_step
    logger.info(f"[prep] processed={processed_path} elapsed={preprocess_elapsed:.2f}s")
    
    # Update progress
    if progress_callback:
        progress_callback(10, 100)

    # Diarization
    t_step = time.time()
    try:
        pipeline = model_manager.get_diarization_pipeline(settings.PYANNOTE_AUTH_TOKEN)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Configure pipeline parameters
        config_params = {}
        if hasattr(pipeline, "segmentation") and hasattr(pipeline.segmentation, "threshold"):
            config_params["threshold"] = vad_threshold
        if hasattr(pipeline, "min_speakers"):
            config_params["min_speakers"] = min_speakers
        if hasattr(pipeline, "max_speakers"):
            config_params["max_speakers"] = max_speakers
        
        # Run diarization
        diarization = pipeline(processed_path, **config_params)
        diarization_elapsed = time.time() - t_step
        diar_segments = list(diarization.itertracks(yield_label=True))
        logger.info(f"[diarization] segments={len(diar_segments)} elapsed={diarization_elapsed:.2f}s")
        
        # Update progress
        if progress_callback:
            progress_callback(30, 100)
    except Exception as e:
        logger.exception("[diarization] failed")
        raise RuntimeError(f"Diarization failed: {e}") from e

    # Load Whisper model
    t_step = time.time()
    try:
        model = model_manager.get_whisper_model(model_size)
        model_load_elapsed = time.time() - t_step
        logger.info(f"[whisper] loaded '{model_size}' elapsed={model_load_elapsed:.2f}s")
        
        # Update progress
        if progress_callback:
            progress_callback(40, 100)
    except Exception as e:
        logger.exception("[whisper] model loading failed")
        raise RuntimeError(f"Model loading failed: {e}") from e

    # Transcribe segments
    full_audio = AudioSegment.from_wav(processed_path)
    transcription_elapsed_total = 0.0
    temp_files = []
    
    for idx, (turn, _, speaker) in enumerate(diar_segments, 1):
        seg_start_ms = int(turn.start * 1000)
        seg_end_ms = int(turn.end * 1000)
        
        # Validate segment times
        if seg_end_ms <= seg_start_ms or seg_end_ms > len(full_audio):
            logger.warning(f"[segment {idx}] invalid times {turn.start}-{turn.end}, skipping")
            continue
        
        try:
            segment_audio = full_audio[seg_start_ms:seg_end_ms]
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as seg_file:
                segment_audio.export(seg_file.name, format="wav")
                seg_path = seg_file.name
                temp_files.append(seg_path)
                
                # Transcribe segment
                t_seg = time.time()
                audio_array = whisper.load_audio(seg_path)
                
                # Ensure proper data type
                if isinstance(audio_array, list):
                    audio_array = np.array(audio_array, dtype=np.float32)
                if hasattr(audio_array, "numpy"):
                    audio_array = audio_array.cpu().numpy()
                if audio_array.dtype != np.float32:
                    audio_array = audio_array.astype(np.float32)
                
                # Run transcription
                result = model.transcribe(
                    audio_array,
                    language=LANGUAGE_MAP.get(language, "es"),
                    temperature=whisper_temp,
                    beam_size=beam_size,
                    best_of=best_of,
                    compression_ratio_threshold=compression_ratio_threshold,
                    logprob_threshold=logprob_threshold,
                    no_speech_threshold=no_speech_threshold,
                    condition_on_previous_text=condition_on_previous_text,
                    initial_prompt=initial_prompt,
                    length_penalty=length_penalty,
                    patience=patience,
                    suppress_blank=suppress_blank,
                    suppress_tokens=parsed_suppress_tokens,
                    word_timestamps=word_timestamps
                )
                
                seg_elapsed = time.time() - t_seg
                transcription_elapsed_total += seg_elapsed
                text = post_process_chilean_spanish(result.get("text", ""))
                
                logger.info(f"[segment {idx}] speaker={speaker} {turn.start:.2f}-{turn.end:.2f}s chars={len(text)} elapsed={seg_elapsed:.2f}s")
                res_segments.append({
                    "index": idx,
                    "speaker": speaker,
                    "start": float(turn.start),
                    "end": float(turn.end),
                    "duration": round(turn.end - turn.start, 3),
                    "text": text
                })
                
                # Update progress
                if progress_callback:
                    progress = 40 + int((idx / len(diar_segments)) * 50)
                    progress_callback(min(progress, 90), 100)
        
        except Exception as e:
            logger.error(f"[segment {idx}] transcription failed: {e}")
    
    # Cleanup temporary files
    for path in temp_files:
        try:
            if os.path.exists(path):
                os.remove(path)
        except Exception:
            pass

    # Save transcript
    transcript_id = f"transcript_{int(time.time())}"
    transcript_path = os.path.join(settings.TRANSCRIPT_DIR, f"{transcript_id}.json")
    os.makedirs(settings.TRANSCRIPT_DIR, exist_ok=True)
    
    with open(transcript_path, "w", encoding="utf-8") as f:
        json.dump(res_segments, f, ensure_ascii=False, indent=2)
    
    # Cleanup models if requested
    if not keep_cache:
        try:
            model_manager.clear_cache()
        except Exception as e:
            logger.warning(f"Model cache clearance failed: {e}")

    # Final metrics
    total_elapsed = time.time() - t_global
    logger.info(
        "[summary] file='%s' total=%.2fs preprocess=%.2f diar=%.2f model_load=%.2f transcribe=%.2f segments=%d",
        os.path.basename(audio_path), total_elapsed, preprocess_elapsed, 
        diarization_elapsed, model_load_elapsed, transcription_elapsed_total, 
        len(res_segments)
    )
    
    return {
        "transcript_id": transcript_id,
        "transcript_path": transcript_path,
        "segments": res_segments,
        "timings": {
            "preprocess_s": round(preprocess_elapsed, 2),
            "diarization_s": round(diarization_elapsed, 2),
            "model_load_s": round(model_load_elapsed, 2),
            "transcription_s": round(transcription_elapsed_total, 2),
            "total_s": round(total_elapsed, 2)
        },
        "audio_duration": len(full_audio) / 1000,
        "segment_count": len(res_segments)
    }

@router.post("/api/diarization/transcribe")
async def diarization_transcribe(
    audio: UploadFile = File(..., description="Audio file (wav, mp3, m4a, etc.)"),
    language: str = Form(DEFAULT_CONFIG["language"]),
    model_size: str = Form(DEFAULT_CONFIG["model_size"]),
    min_speakers: int = Form(DEFAULT_CONFIG["min_speakers"]),
    max_speakers: int = Form(DEFAULT_CONFIG["max_speakers"]),
    vad_threshold: float = Form(DEFAULT_CONFIG["vad_threshold"]),
    noise_reduce: bool = Form(DEFAULT_CONFIG["noise_reduce"]),
    reduction_db: int = Form(DEFAULT_CONFIG["reduction_db"]),
    voice_enhance: bool = Form(DEFAULT_CONFIG["voice_enhance"]),
    apply_gain: bool = Form(DEFAULT_CONFIG["apply_gain"]),
    target_lufs: float = Form(DEFAULT_CONFIG["target_lufs"]),
    remove_silence: bool = Form(DEFAULT_CONFIG["remove_silence"]),
    silence_thresh: int = Form(DEFAULT_CONFIG["silence_thresh"]),
    min_silence_len: int = Form(DEFAULT_CONFIG["min_silence_len"]),
    beam_size: int = Form(DEFAULT_CONFIG["beam_size"]),
    best_of: int = Form(DEFAULT_CONFIG["best_of"]),
    whisper_temp: float = Form(DEFAULT_CONFIG["whisper_temp"]),
    temperature_increment_on_fallback: float = Form(DEFAULT_CONFIG["temperature_increment_on_fallback"]),
    compression_ratio_threshold: float = Form(DEFAULT_CONFIG["compression_ratio_threshold"]),
    logprob_threshold: float = Form(DEFAULT_CONFIG["logprob_threshold"]),
    no_speech_threshold: float = Form(DEFAULT_CONFIG["no_speech_threshold"]),
    condition_on_previous_text: bool = Form(DEFAULT_CONFIG["condition_on_previous_text"]),
    initial_prompt: str | None = Form(DEFAULT_CONFIG["initial_prompt"]),
    length_penalty: float = Form(DEFAULT_CONFIG["length_penalty"]),
    patience: float | None = Form(DEFAULT_CONFIG["patience"]),
    suppress_blank: bool = Form(DEFAULT_CONFIG["suppress_blank"]),
    suppress_tokens: str = Form(DEFAULT_CONFIG["suppress_tokens"]),
    word_timestamps: bool = Form(DEFAULT_CONFIG["word_timestamps"]),
    keep_cache: bool = Form(DEFAULT_CONFIG["keep_cache"])
):
    """Endpoint for diarization and transcription."""
    # Save uploaded file
    try:
        audio_path = os.path.join(settings.ORIGINALS_DIR, f"{int(time.time())}_{audio.filename}")
        os.makedirs(settings.ORIGINALS_DIR, exist_ok=True)
        
        with open(audio_path, "wb") as f:
            content = await audio.read()
            f.write(content)
        logger.info(f"Saved upload: {audio_path} ({len(content)} bytes)")
    
    except Exception as e:
        logger.error(f"File upload failed: {e}")
        raise HTTPException(500, "File upload failed") from e

    # Process audio
    try:
        out = process_diarization_file(
            audio_path=audio_path,
            language=language,
            model_size=model_size,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            vad_threshold=vad_threshold,
            noise_reduce=noise_reduce,
            reduction_db=reduction_db,
            voice_enhance=voice_enhance,
            apply_gain=apply_gain,
            target_lufs=target_lufs,
            remove_silence=remove_silence,
            silence_thresh=silence_thresh,
            min_silence_len=min_silence_len,
            beam_size=beam_size,
            best_of=best_of,
            whisper_temp=whisper_temp,
            temperature_increment_on_fallback=temperature_increment_on_fallback,
            compression_ratio_threshold=compression_ratio_threshold,
            logprob_threshold=logprob_threshold,
            no_speech_threshold=no_speech_threshold,
            condition_on_previous_text=condition_on_previous_text,
            initial_prompt=initial_prompt,
            length_penalty=length_penalty,
            patience=patience,
            suppress_blank=suppress_blank,
            suppress_tokens=suppress_tokens,
            word_timestamps=word_timestamps,
            keep_cache=keep_cache
        )
        return JSONResponse(out)
    
    finally:
        # Cleanup original file
        try:
            if os.path.exists(audio_path):
                os.remove(audio_path)
        except Exception as e:
            logger.warning(f"Cleanup failed for {audio_path}: {e}")

@router.get("/models/whisper")
def list_whisper_models():
    """List available Whisper models."""
    return {"available_models": whisper.available_models()}


@router.post("/api/diarization/transcribe_advanced")
async def diarization_transcribe_advanced(
    audio: UploadFile = File(..., description="Audio file (wav, mp3, m4a, etc.)"),
    language: str = Form(DEFAULT_CONFIG["language"]),
    model_size: str = Form(DEFAULT_CONFIG["model_size"]),
    min_speakers: int = Form(DEFAULT_CONFIG["min_speakers"]),
    max_speakers: int = Form(DEFAULT_CONFIG["max_speakers"]),
    vad_threshold: float = Form(DEFAULT_CONFIG["vad_threshold"]),
    noise_reduce: bool = Form(DEFAULT_CONFIG["noise_reduce"]),
    reduction_db: int = Form(DEFAULT_CONFIG["reduction_db"]),
    voice_enhance: bool = Form(DEFAULT_CONFIG["voice_enhance"]),
    apply_gain: bool = Form(DEFAULT_CONFIG["apply_gain"]),
    target_lufs: float = Form(DEFAULT_CONFIG["target_lufs"]),
    remove_silence: bool = Form(DEFAULT_CONFIG["remove_silence"]),
    silence_thresh: int = Form(DEFAULT_CONFIG["silence_thresh"]),
    min_silence_len: int = Form(DEFAULT_CONFIG["min_silence_len"]),
    beam_size: int = Form(DEFAULT_CONFIG["beam_size"]),
    best_of: int = Form(DEFAULT_CONFIG["best_of"]),
    whisper_temp: float = Form(DEFAULT_CONFIG["whisper_temp"]),
    temperature_increment_on_fallback: float = Form(DEFAULT_CONFIG["temperature_increment_on_fallback"]),
    compression_ratio_threshold: float = Form(DEFAULT_CONFIG["compression_ratio_threshold"]),
    logprob_threshold: float = Form(DEFAULT_CONFIG["logprob_threshold"]),
    no_speech_threshold: float = Form(DEFAULT_CONFIG["no_speech_threshold"]),
    condition_on_previous_text: bool = Form(DEFAULT_CONFIG["condition_on_previous_text"]),
    initial_prompt: str | None = Form(DEFAULT_CONFIG["initial_prompt"]),
    length_penalty: float = Form(DEFAULT_CONFIG["length_penalty"]),
    patience: float | None = Form(DEFAULT_CONFIG["patience"]),
    suppress_blank: bool = Form(DEFAULT_CONFIG["suppress_blank"]),
    suppress_tokens: str = Form(DEFAULT_CONFIG["suppress_tokens"]),
    word_timestamps: bool = Form(DEFAULT_CONFIG["word_timestamps"]),
    keep_cache: bool = Form(DEFAULT_CONFIG["keep_cache"])
):
    """
    Advanced endpoint for diarization and transcription with all options exposed.
    """
    # Save uploaded file
    try:
        audio_path = os.path.join(settings.ORIGINALS_DIR, f"{int(time.time())}_{audio.filename}")
        os.makedirs(settings.ORIGINALS_DIR, exist_ok=True)
        with open(audio_path, "wb") as f:
            content = await audio.read()
            f.write(content)
        logger.info(f"Saved upload: {audio_path} ({len(content)} bytes)")
    except Exception as e:
        logger.error(f"File upload failed: {e}")
        raise HTTPException(500, "File upload failed") from e

    # Process audio
    try:
        out = process_diarization_file(
            audio_path=audio_path,
            language=language,
            model_size=model_size,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            vad_threshold=vad_threshold,
            noise_reduce=noise_reduce,
            reduction_db=reduction_db,
            voice_enhance=voice_enhance,
            apply_gain=apply_gain,
            target_lufs=target_lufs,
            remove_silence=remove_silence,
            silence_thresh=silence_thresh,
            min_silence_len=min_silence_len,
            beam_size=beam_size,
            best_of=best_of,
            whisper_temp=whisper_temp,
            temperature_increment_on_fallback=temperature_increment_on_fallback,
            compression_ratio_threshold=compression_ratio_threshold,
            logprob_threshold=logprob_threshold,
            no_speech_threshold=no_speech_threshold,
            condition_on_previous_text=condition_on_previous_text,
            initial_prompt=initial_prompt,
            length_penalty=length_penalty,
            patience=patience,
            suppress_blank=suppress_blank,
            suppress_tokens=suppress_tokens,
            word_timestamps=word_timestamps,
            keep_cache=keep_cache
        )
        return JSONResponse(out)
    finally:
        # Cleanup original file
        try:
            if os.path.exists(audio_path):
                os.remove(audio_path)
        except Exception as e:
            logger.warning(f"Cleanup failed for {audio_path}: {e}")