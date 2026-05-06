from __future__ import annotations

import builtins
import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from TTS.api import TTS

from common import ensure_output_dir


TEXT = "Hola. Esta es una prueba corta de voz en espanol latino."
MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"


def main() -> None:
    device = os.environ.get("XTTS_DEVICE", "cpu").lower()
    use_gpu = device in {"cuda", "gpu"}
    label = "gpu" if use_gpu else "cpu"
    out_dir = ensure_output_dir("xtts")
    out_path = out_dir / f"{label}_5s_benchmark.wav"
    metadata_path = out_dir / f"{label}_5s_benchmark.json"

    builtins.input = lambda *args, **kwargs: "y"
    original_torch_load = torch.load

    def patched_torch_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_torch_load(*args, **kwargs)

    torch.load = patched_torch_load
    torch.set_num_threads(torch.get_num_threads())

    reference = Path(__file__).resolve().parents[1] / "reference.wav"
    if not reference.exists():
        raise FileNotFoundError("reference.wav is required for XTTS voice cloning.")
    if use_gpu and not torch.cuda.is_available():
        raise RuntimeError("XTTS_DEVICE requests GPU, but torch.cuda.is_available() is false.")

    load_start = time.perf_counter()
    tts = TTS(MODEL, gpu=use_gpu)
    load_seconds = time.perf_counter() - load_start

    infer_start = time.perf_counter()
    wav = tts.tts(text=TEXT, speaker_wav=str(reference), language="es")
    infer_seconds = time.perf_counter() - infer_start

    sr = getattr(tts.synthesizer, "output_sample_rate", 24000)
    audio = np.asarray(wav)
    if audio.ndim > 1:
        audio = np.squeeze(audio)
    sf.write(out_path, audio, sr)

    generated_seconds = float(audio.shape[0]) / float(sr)
    result = {
        "model": MODEL,
        "device": label,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_num_threads": torch.get_num_threads(),
        "text": TEXT,
        "sample_rate": sr,
        "generated_seconds": generated_seconds,
        "model_load_seconds": load_seconds,
        "inference_wall_seconds": infer_seconds,
        "realtime_factor": infer_seconds / generated_seconds,
        "audio_per_wall_second": generated_seconds / infer_seconds,
        "path": str(out_path),
    }
    metadata_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
