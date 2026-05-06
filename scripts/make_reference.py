from __future__ import annotations

from pathlib import Path

from common import ensure_mecabrc, stub_mecab

ensure_mecabrc()
stub_mecab()
from melo.api import TTS


def main() -> None:
    out_path = Path(__file__).resolve().parents[1] / "reference.wav"
    model = TTS(language="ES", device="cpu")
    speaker_ids = model.hps.data.spk2id
    text = "Esta es una referencia breve para probar voz clonada en espa\\u00f1ol latino."
    model.tts_to_file(text, speaker_ids["ES"], str(out_path), speed=1.0)
    print(out_path)


if __name__ == "__main__":
    main()
