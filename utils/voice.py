import io
import numpy as np
import soundfile as sf


def transcribe_audio(audio_bytes: bytes, model) -> str:
    """
    Convert raw WAV bytes to a numpy array and run it through the
    HuggingFace Whisper ASR pipeline. Returns the transcript string.
    """
    audio_buffer = io.BytesIO(audio_bytes)
    audio_array, sample_rate = sf.read(audio_buffer)

    # Collapse stereo to mono
    if len(audio_array.shape) > 1:
        audio_array = audio_array.mean(axis=1)

    result = model(
        {"array": audio_array.astype(np.float32), "sampling_rate": sample_rate}
    )
    return result["text"].strip()
