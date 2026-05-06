from __future__ import annotations

import json
from pathlib import Path

import torch
from bark import SAMPLE_RATE, generate_audio, preload_models

from common import ensure_output_dir, load_prompts, write_audio


def main() -> None:
    prompts = load_prompts()
    out_dir = ensure_output_dir("bark")
    original_torch_load = torch.load

    def patched_torch_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_torch_load(*args, **kwargs)

    torch.load = patched_torch_load
    preload_models()

    results = []
    for key in ["default_text", "numbers", "dialogue"]:
        text = prompts[key]
        audio = generate_audio(text)
        results.append(write_audio(out_dir / f"{key}.wav", audio, SAMPLE_RATE))

    (out_dir / "metadata.json").write_text(
        json.dumps([r.__dict__ for r in results], ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
