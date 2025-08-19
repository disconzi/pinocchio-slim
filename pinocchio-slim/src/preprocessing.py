import numpy as np
import noisereduce as nr
from pydub import AudioSegment, effects
from pydub.effects import compress_dynamic_range
from pydub.silence import detect_nonsilent
import logging, os, time
from typing import Dict, Any

logger = logging.getLogger(__name__)

def enhance_audio(audio: AudioSegment, params: Dict[str, Any]) -> AudioSegment:
    """Enhance audio quality through noise reduction, voice enhancement, and gain adjustment."""
    start = time.time()
    logger.info(f"[enhance] start duration={len(audio)/1000:.2f}s sr={audio.frame_rate} ch={audio.channels}")
    
    # Noise reduction
    if params.get('noise_reduce', False):
        logger.info("[enhance] noise reduction ON")
        try:
            raw = np.array(audio.get_array_of_samples())
            if audio.channels > 1:
                raw = raw.reshape((-1, audio.channels)).mean(axis=1)
            
            max_int = float(2 ** (8 * audio.sample_width - 1))
            samples = (raw / max_int).astype(np.float32)
            sr = audio.frame_rate
            
            # Improved noise window selection
            if len(samples) > sr * 0.5:  # At least 0.5s of audio
                noise_window = min(len(samples), int(sr * 1.0))  # 1-second window
                start_idx = np.argmin([np.sqrt(np.mean(samples[i:i+noise_window]**2)) 
                                      for i in range(0, len(samples) - noise_window, noise_window // 4)])
                noise_clip = samples[start_idx:start_idx+noise_window]
            else:
                noise_clip = samples
                start_idx = 0
                
            prop = min(params.get('reduction_db', 25) / 40, 1.0)
            logger.debug(f"[enhance] noise window start={start_idx} prop={prop:.3f}")
            
            reduced = nr.reduce_noise(
                y=samples,
                y_noise=noise_clip,
                sr=sr,
                prop_decrease=prop,
                stationary=False,
                n_fft=512,
                win_length=256
            )
            
            # Convert back to audio segment
            reduced_int16 = (np.clip(reduced, -1, 1) * 32767).astype(np.int16).tobytes()
            audio = AudioSegment(
                data=reduced_int16, 
                sample_width=2, 
                frame_rate=sr, 
                channels=1
            )
        except Exception as e:
            logger.error(f"[enhance] noise reduction failed: {e}")
    
    # Voice enhancement
    if params.get('voice_enhance', False):
        logger.info("[enhance] voice enhancement ON")
        try:
            audio = audio.low_pass_filter(3400).high_pass_filter(300)
            audio = compress_dynamic_range(
                audio, 
                threshold=-50.0, 
                ratio=4.0, 
                attack=5, 
                release=200
            )
        except Exception as e:
            logger.warning(f"[enhance] voice enhancement skipped: {e}")
    
    # Gain adjustment
    if params.get('apply_gain', False):
        target_lufs = params.get('target_lufs', -16)
        if audio.dBFS != float('-inf'):
            gain_needed = max(target_lufs - audio.dBFS, 0)
            logger.info(f"[enhance] gain apply {gain_needed:.2f} dB (current {audio.dBFS:.2f})")
            audio = audio.apply_gain(gain_needed)
    
    logger.info(f"[enhance] done duration={len(audio)/1000:.2f}s elapsed={time.time()-start:.2f}s")
    return audio

def remove_silence(audio: AudioSegment, silence_thresh: float, min_silence_len: int) -> AudioSegment:
    """Remove silent portions from audio."""
    logger.info(f"[silence] removing silence silence_thresh={silence_thresh}dB min_len={min_silence_len}ms")
    
    try:
        # Adjust parameters based on audio length
        min_silence_len = max(min_silence_len, 100)  # Minimum 100ms
        silence_thresh = max(silence_thresh, -60)    # Cap at -60dB
        
        ranges = detect_nonsilent(
            audio, 
            min_silence_len=min_silence_len, 
            silence_thresh=silence_thresh
        )
        
        if not ranges:
            logger.info("[silence] no non-silent ranges detected (keeping original)")
            return audio
            
        combined = AudioSegment.empty()
        pad = min(100, len(audio) // 20)  # Adaptive padding (max 100ms)
        
        for start, end in ranges:
            combined += audio[max(0, start - pad):min(len(audio), end + pad)]
        
        logger.info(f"[silence] kept {len(ranges)} segments -> new_duration={len(combined)/1000:.2f}s")
        return combined
    except Exception as e:
        logger.error(f"[silence] error removing silence: {e}")
        return audio

def apply_audio_treatments(audio_path: str, params: Dict[str, Any]) -> str:
    """Apply all audio preprocessing treatments."""
    t0 = time.time()
    logger.info(f"[process] load {audio_path}")
    
    try:
        # Load audio
        audio = AudioSegment.from_file(audio_path)
        
        # Apply enhancements
        audio = enhance_audio(audio, params)
        
        # Remove silence if requested
        if params.get('remove_silence', False):
            audio = remove_silence(
                audio,
                silence_thresh=params.get('silence_thresh', -45),
                min_silence_len=params.get('min_silence_len', 250)
            )
        
        # Save processed file
        processed_path = audio_path.replace(".wav", "_processed.wav")
        audio.export(processed_path, format="wav", bitrate="192k")
        
        logger.info(f"[process] wrote {processed_path} duration={len(audio)/1000:.2f}s total_elapsed={time.time()-t0:.2f}s")
        return processed_path
    except Exception as e:
        logger.error(f"[process] failed to process audio: {e}")
        raise RuntimeError(f"Audio processing failed: {e}") from e