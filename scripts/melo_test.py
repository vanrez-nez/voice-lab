from __future__ import annotations

import json

import soundfile as sf
from common import ensure_mecabrc, stub_mecab

ensure_mecabrc()
stub_mecab()
from melo.api import TTS

from common import ensure_output_dir, load_prompts


def main() -> None:
    prompts = load_prompts()
    out_dir = ensure_output_dir("melo")

    tts = TTS(language="ES", device="cpu")
    results = []
    speaker_ids = tts.hps.data.spk2id
    for key in ["default_text", "numbers", "dialogue"]:
        text = prompts[key]
        out_path = out_dir / f"{key}.wav"
        tts.tts_to_file(text, speaker_ids["ES"], str(out_path), speed=1.0)
        info = sf.info(str(out_path))
        results.append(
            {
                "model": "melo",
                "prompt": key,
                "path": str(out_path),
                "sample_rate": info.samplerate,
                "seconds": info.frames / info.samplerate,
            }
        )

    (out_dir / "metadata.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
