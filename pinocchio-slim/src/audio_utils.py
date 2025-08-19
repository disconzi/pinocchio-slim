import torch
import torchaudio
import logging

logger = logging.getLogger(__name__)

def load_audio_batch(paths, target_sr: int = 16000) -> torch.Tensor:
    """Load multiple audio files into a batch tensor, resampled + padded"""
    batch = []
    for path in paths:
        try:
            waveform, sample_rate = torchaudio.load(path)
            if sample_rate != target_sr:
                waveform = torchaudio.functional.resample(
                    waveform, orig_freq=sample_rate, new_freq=target_sr
                )
            # mix to mono
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            batch.append(waveform.squeeze(0))
        except Exception as e:
            logger.exception(f"Error loading {path}: {e}")
            batch.append(torch.zeros(target_sr * 30))  # fallback 30s silence

    max_len = max(wav.shape[0] for wav in batch)
    batch = [torch.nn.functional.pad(wav, (0, max_len - wav.shape[0])) for wav in batch]
    return torch.stack(batch)