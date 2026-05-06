from __future__ import annotations

import os
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "prompts" / "es_latam.json"
OUTPUTS = ROOT / "outputs"


@dataclass(frozen=True)
class AudioResult:
    model: str
    prompt: str
    path: Path
    sample_rate: int
    seconds: float


def load_prompts() -> dict[str, str]:
    return json.loads(PROMPTS.read_text(encoding="utf-8"))


def ensure_mecabrc() -> Path:
    targets: list[Path] = []
    try:
        import unidic
        targets.append(Path(unidic.DICDIR))
    except ImportError:
        pass

    try:
        import unidic_lite
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("unidic-lite is required for MeloTTS") from exc

    lite_dicdir = Path(unidic_lite.DICDIR)
    targets.append(lite_dicdir)
    mecabrc = None
    for dicdir in targets:
        dicdir.mkdir(parents=True, exist_ok=True)
        dicrc = dicdir / "dicrc"
        source_dicrc = lite_dicdir / "dicrc"
        if not dicrc.exists() and source_dicrc.exists():
            dicrc.write_text(source_dicrc.read_text(encoding="utf-8"), encoding="utf-8")
        current = dicdir / "mecabrc"
        current.write_text(f"dicdir = {dicdir}\n", encoding="utf-8")
        if mecabrc is None:
            mecabrc = current

    assert mecabrc is not None
    os.environ["MECABRC"] = str(mecabrc)
    return mecabrc


def stub_mecab() -> None:
    try:
        import MeCab
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("mecab-python3 is required for MeloTTS") from exc

    class _DummyTagger:
        def parse(self, text: str) -> str:
            return text

        def parseToNode(self, text: str) -> None:
            return None

    MeCab.Tagger = lambda *args, **kwargs: _DummyTagger()


def ensure_output_dir(model: str) -> Path:
    out = OUTPUTS / model
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_audio(path: Path, audio: Any, sample_rate: int) -> AudioResult:
    array = np.asarray(audio)
    if array.ndim > 1:
        array = np.squeeze(array)
    sf.write(path, array, sample_rate)
    seconds = float(array.shape[0]) / float(sample_rate)
    return AudioResult(
        model=path.parent.name,
        prompt=path.stem,
        path=path,
        sample_rate=sample_rate,
        seconds=seconds,
    )


def save_report(path: Path, results: list[AudioResult]) -> None:
    lines = ["# Run Report", ""]
    for result in results:
        lines.append(
            f"- `{result.model}` `{result.prompt}` -> `{result.path.name}` "
            f"({result.seconds:.2f}s @ {result.sample_rate} Hz)"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
