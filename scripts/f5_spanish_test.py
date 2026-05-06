from __future__ import annotations

import json
from pathlib import Path

from common import ensure_output_dir, load_prompts, write_audio


def main() -> None:
    prompts = load_prompts()
    out_dir = ensure_output_dir("f5_spanish")

    try:
        from f5_tts.api import F5TTS
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("f5-tts is not installed") from exc

    reference = Path(__file__).resolve().parents[1] / "reference.wav"
    if not reference.exists():
        raise FileNotFoundError(
            "reference.wav is missing; create or copy a short Spanish reference clip before running F5-Spanish."
        )

    model = F5TTS()
    results = []
    for key in ["default_text", "emotion", "long_form"]:
        text = prompts[key]
        audio, sr, _ = model.infer(
            ref_file=str(reference),
            ref_text=prompts["default_text"],
            gen_text=text,
            remove_silence=False,
        )
        results.append(write_audio(out_dir / f"{key}.wav", audio, sr))

    (out_dir / "metadata.json").write_text(
        json.dumps([r.__dict__ for r in results], ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
