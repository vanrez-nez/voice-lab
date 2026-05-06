from __future__ import annotations

import json
import builtins
from pathlib import Path

import torch
from TTS.api import TTS

from common import ensure_output_dir, load_prompts, write_audio


def main() -> None:
    prompts = load_prompts()
    out_dir = ensure_output_dir("xtts")
    builtins.input = lambda *args, **kwargs: "y"
    original_torch_load = torch.load

    def patched_torch_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_torch_load(*args, **kwargs)

    torch.load = patched_torch_load
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=False)

    reference = Path(__file__).resolve().parents[1] / "reference.wav"
    if not reference.exists():
        raise FileNotFoundError(
            "reference.wav is missing; create or copy a short Spanish reference clip before running XTTS."
        )

    results = []
    built_in = tts.tts(text=prompts["default_text"], speaker="Ana Florence", language="es")
    sr = getattr(tts.synthesizer, "output_sample_rate", 24000)
    results.append(write_audio(out_dir / "default_speaker.wav", built_in, sr))

    for key in ["narration", "long_form"]:
        text = prompts[key]
        out = out_dir / f"{key}_clone.wav"
        wav = tts.tts(text=text, speaker_wav=str(reference), language="es")
        results.append(write_audio(out, wav, sr))

    (out_dir / "metadata.json").write_text(
        json.dumps([r.__dict__ for r in results], ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
