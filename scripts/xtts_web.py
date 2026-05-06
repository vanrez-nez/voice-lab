from __future__ import annotations

import base64
import builtins
import mimetypes
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import soundfile as sf
import requests
import torch
from flask import Flask, Response, abort, jsonify, request, send_from_directory, stream_with_context
from TTS.api import TTS
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts
from werkzeug.utils import secure_filename

from common import OUTPUTS


MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
MODEL_DIR = Path.home() / ".local" / "share" / "tts" / "tts_models--multilingual--multi-dataset--xtts_v2"
ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIST = ROOT / "frontend" / "dist"
REFERENCE = ROOT / "reference.wav"
REFERENCES_DIR = ROOT / "references"
REFERENCE_EXTENSIONS = {".wav", ".mp3", ".flac"}
WEB_OUTPUTS = OUTPUTS / "xtts" / "web"
WHISPER_OUTPUTS = OUTPUTS / "whisper"
CHAT_OUTPUTS = OUTPUTS / "chat"
WHISPER_BASE_URL = os.environ.get("WHISPER_BASE_URL", "http://whisper:8080").rstrip("/")
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "small")
WHISPER_MODELS_RAW = os.environ.get("WHISPER_MODELS", "")
CHAT_BACKEND = os.environ.get("CHAT_BACKEND", "local")
CHAT_MODEL = os.environ.get("CHAT_MODEL", os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
CHAT_BASE_URL = os.environ.get("CHAT_BASE_URL", os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
LANGUAGE = "es"
DEFAULT_TEXT = "Hola. Esta es una prueba de voz en espanol latino."
DEFAULT_PARAMS: dict[str, object] = {
    "temperature": 0.65,
    "length_penalty": 1.0,
    "repetition_penalty": 10.0,
    "top_k": 50,
    "top_p": 0.75,
    "do_sample": False,
    "num_beams": 1,
    "speed": 1.0,
    "split_text": True,
    "stream_chunk_size": 40,
    "overlap_wav_len": 2048,
    "hf_generate_kwargs": "{}",
}
DEFAULT_WHISPER_PARAMS: dict[str, object] = {
    "model": WHISPER_MODEL,
    "language": LANGUAGE,
    "temperature": 0.0,
    "prompt": "",
    "task": "transcribe",
}
DEFAULT_CHAT_PROMPT = "Responde en espanol, con una frase corta y natural."

app = Flask(__name__, static_folder=str(FRONTEND_DIST / "assets"), static_url_path="/assets")
_model_lock = threading.RLock()
_tts: TTS | None = None
_xtts: Xtts | None = None
_device_label: str | None = None
_stream_jobs: dict[str, dict[str, object]] = {}


def patch_torch_load() -> None:
    original_torch_load = torch.load
    if getattr(original_torch_load, "_xtts_patched", False):
        return

    def patched_torch_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_torch_load(*args, **kwargs)

    patched_torch_load._xtts_patched = True  # type: ignore[attr-defined]
    torch.load = patched_torch_load


def normalize_device(device: str) -> str:
    return "gpu" if device == "gpu" else "cpu"


def get_tts(device: str) -> TTS:
    global _tts, _device_label
    use_gpu = device == "gpu"
    if use_gpu and not torch.cuda.is_available():
        raise RuntimeError("GPU was requested, but CUDA is not available in this environment.")

    with _model_lock:
        if _tts is not None and _device_label == device:
            return _tts

        builtins.input = lambda *args, **kwargs: "y"
        patch_torch_load()
        _tts = TTS(MODEL, gpu=use_gpu)
        _device_label = device
        return _tts


def get_xtts(device: str) -> Xtts:
    global _xtts, _device_label
    use_gpu = device == "gpu"
    if use_gpu and not torch.cuda.is_available():
        raise RuntimeError("GPU was requested, but CUDA is not available in this environment.")
    if not (MODEL_DIR / "config.json").exists():
        raise RuntimeError("XTTS model files are not downloaded yet. Generate one file first to populate .tts-cache.")

    with _model_lock:
        if _xtts is not None and _device_label == device:
            return _xtts

        builtins.input = lambda *args, **kwargs: "y"
        patch_torch_load()
        config = XttsConfig()
        config.load_json(str(MODEL_DIR / "config.json"))
        _xtts = Xtts.init_from_config(config)
        _xtts.load_checkpoint(config, checkpoint_dir=str(MODEL_DIR), eval=True)
        _xtts.to("cuda" if use_gpu else "cpu")
        _device_label = device
        return _xtts


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return slug[:36] or "xtts"


def status() -> dict[str, object]:
    return {
        "device": _device_label or "not loaded",
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "default_device": os.environ.get("XTTS_DEVICE", "gpu" if torch.cuda.is_available() else "cpu"),
    }


def default_params() -> dict[str, object]:
    return dict(DEFAULT_PARAMS)


def whisper_model_options() -> list[dict[str, str]]:
    options: list[dict[str, str]] = []
    raw_entries = [entry.strip() for entry in WHISPER_MODELS_RAW.split(",") if entry.strip()]
    for entry in raw_entries:
        if "=" not in entry:
            continue
        model, base_url = entry.split("=", 1)
        model = model.strip()
        base_url = base_url.strip().rstrip("/")
        if model and base_url:
            options.append({"id": model, "name": model, "base_url": base_url})
    if not options:
        options.append({"id": WHISPER_MODEL, "name": WHISPER_MODEL, "base_url": WHISPER_BASE_URL})
    if WHISPER_MODEL not in {option["id"] for option in options}:
        options.insert(0, {"id": WHISPER_MODEL, "name": WHISPER_MODEL, "base_url": WHISPER_BASE_URL})
    return options


def resolve_whisper_model(model_id: object | None = None) -> dict[str, str]:
    requested = str(model_id or WHISPER_MODEL).strip() or WHISPER_MODEL
    options = whisper_model_options()
    for option in options:
        if option["id"] == requested:
            return option
    allowed = ", ".join(option["id"] for option in options)
    raise ValueError(f"STT model must be one of: {allowed}.")


def voice_options() -> list[dict[str, str]]:
    options: list[dict[str, str]] = []
    if REFERENCE.exists():
        options.append({"id": REFERENCE.relative_to(ROOT).as_posix(), "name": REFERENCE.name})

    if REFERENCES_DIR.exists():
        for path in sorted(REFERENCES_DIR.rglob("*")):
            if path.is_file() and path.suffix.lower() in REFERENCE_EXTENSIONS:
                relative = path.relative_to(ROOT).as_posix()
                options.append({"id": relative, "name": relative})

    return options


def default_voice() -> str:
    options = voice_options()
    return options[0]["id"] if options else ""


def resolve_voice(voice_id: str) -> Path:
    for option in voice_options():
        if option["id"] == voice_id:
            return ROOT / option["id"]
    raise ValueError("Select a valid voice reference file.")


def parse_hf_generate_kwargs(raw_value: str) -> dict[str, object]:
    try:
        value = json.loads(raw_value)
    except json.JSONDecodeError as exc:
        raise ValueError("hf_generate_kwargs must be a JSON object.") from exc
    if not isinstance(value, dict):
        raise ValueError("hf_generate_kwargs must be a JSON object.")
    return value


def request_payload() -> dict[str, object]:
    if request.is_json:
        return request.get_json(silent=True) or {}
    return request.form.to_dict()


def parse_float_value(data: dict[str, object], name: str, fallback: float, minimum: float, maximum: float) -> float:
    raw_value = str(data.get(name, fallback)).strip()
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number.") from exc
    if value < minimum or value > maximum:
        raise ValueError(f"{name} must be between {minimum:g} and {maximum:g}.")
    return value


def parse_int_value(data: dict[str, object], name: str, fallback: int, minimum: int, maximum: int) -> int:
    raw_value = str(data.get(name, fallback)).strip()
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if value < minimum or value > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")
    return value


def parse_bool_value(data: dict[str, object], name: str, fallback: object = False) -> bool:
    value = data.get(name, fallback)
    if isinstance(value, bool):
        return value
    return str(value).lower() in {"1", "true", "yes", "on"}


def parse_generation_params(data: dict[str, object]) -> dict[str, object]:
    hf_generate_kwargs = str(data.get("hf_generate_kwargs", DEFAULT_PARAMS["hf_generate_kwargs"])).strip() or "{}"
    parse_hf_generate_kwargs(hf_generate_kwargs)
    return {
        "temperature": parse_float_value(data, "temperature", float(DEFAULT_PARAMS["temperature"]), 0.01, 2.0),
        "length_penalty": parse_float_value(data, "length_penalty", float(DEFAULT_PARAMS["length_penalty"]), 0.0, 10.0),
        "repetition_penalty": parse_float_value(data, "repetition_penalty", float(DEFAULT_PARAMS["repetition_penalty"]), 0.0, 50.0),
        "top_k": parse_int_value(data, "top_k", int(DEFAULT_PARAMS["top_k"]), 0, 500),
        "top_p": parse_float_value(data, "top_p", float(DEFAULT_PARAMS["top_p"]), 0.0, 1.0),
        "do_sample": parse_bool_value(data, "do_sample", DEFAULT_PARAMS["do_sample"]),
        "num_beams": parse_int_value(data, "num_beams", int(DEFAULT_PARAMS["num_beams"]), 1, 10),
        "speed": parse_float_value(data, "speed", float(DEFAULT_PARAMS["speed"]), 0.05, 3.0),
        "split_text": parse_bool_value(data, "split_text", DEFAULT_PARAMS["split_text"]),
        "stream_chunk_size": parse_int_value(data, "stream_chunk_size", int(DEFAULT_PARAMS["stream_chunk_size"]), 1, 200),
        "overlap_wav_len": parse_int_value(data, "overlap_wav_len", int(DEFAULT_PARAMS["overlap_wav_len"]), 0, 8192),
        "hf_generate_kwargs": hf_generate_kwargs,
    }


def xtts_inference_kwargs(params: dict[str, object]) -> dict[str, object]:
    kwargs = {
        "temperature": params["temperature"],
        "length_penalty": params["length_penalty"],
        "repetition_penalty": params["repetition_penalty"],
        "top_k": params["top_k"],
        "top_p": params["top_p"],
        "do_sample": params["do_sample"],
        "speed": params["speed"],
    }
    kwargs.update(parse_hf_generate_kwargs(str(params.get("hf_generate_kwargs", "{}"))))
    return kwargs


def public_result(item: dict[str, object], filename: str | None = None) -> dict[str, object]:
    output = dict(item)
    filename = filename or Path(str(item.get("path", ""))).name
    output["filename"] = filename
    output["audio_url"] = f"/audio/{filename}"
    output.setdefault("streaming", False)
    return output


def history() -> list[dict[str, object]]:
    WEB_OUTPUTS.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, object]] = []
    for metadata_path in sorted(WEB_OUTPUTS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            item = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        filename = Path(str(item.get("path", ""))).name
        if filename:
            items.append(public_result(item, filename))
    return items[:50]


def whisper_history() -> list[dict[str, object]]:
    WHISPER_OUTPUTS.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, object]] = []
    for metadata_path in sorted(WHISPER_OUTPUTS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            item = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        items.append(item)
    return items[:25]


def chat_history() -> list[dict[str, object]]:
    CHAT_OUTPUTS.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, object]] = []
    for metadata_path in sorted(CHAT_OUTPUTS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            item = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        items.append(item)
    return items[:25]


def chunk_to_float_array(chunk: torch.Tensor) -> np.ndarray:
    audio = chunk.detach().cpu().numpy()
    if audio.ndim > 1:
        audio = np.squeeze(audio)
    return np.clip(audio.astype(np.float32), -1.0, 1.0)


def stream_message(message: dict[str, object]) -> bytes:
    return (json.dumps(message, separators=(",", ":")) + "\n").encode("utf-8")


def whisper_defaults() -> dict[str, object]:
    return dict(DEFAULT_WHISPER_PARAMS)


def chat_defaults() -> dict[str, object]:
    return {
        "prompt": DEFAULT_CHAT_PROMPT,
        "backend": CHAT_BACKEND,
    }


def whisper_status() -> dict[str, object]:
    reachable = False
    error: str | None = None
    device = os.environ.get("WHISPER_DEVICE", "gpu")
    default_model = resolve_whisper_model(WHISPER_MODEL)
    try:
        response = requests.get(default_model["base_url"], timeout=5)
        reachable = response.status_code < 500
    except requests.RequestException as exc:
        error = str(exc)
    return {
        "label": f"whisper.cpp {default_model['id']}",
        "model": default_model["id"],
        "models": [{"id": option["id"], "name": option["name"]} for option in whisper_model_options()],
        "default_model": WHISPER_MODEL,
        "reachable": reachable,
        "device": device,
        "gpu_enabled": device != "cpu",
        "error": error,
    }


def public_whisper_item(item: dict[str, object]) -> dict[str, object]:
    return {
        "filename": item.get("filename"),
        "text": item.get("text", ""),
        "model": item.get("model", WHISPER_MODEL),
        "params": item.get("params", whisper_defaults()),
        "source_name": item.get("source_name"),
        "created_at": item.get("created_at"),
    }


def public_chat_turn(item: dict[str, object]) -> dict[str, object]:
    output = dict(item)
    whisper = output.get("whisper")
    if isinstance(whisper, dict):
        output["whisper"] = public_whisper_item(whisper)
    return output


def lab_bootstrap() -> dict[str, object]:
    voices = voice_options()
    return {
        "xtts": {
            "default_text": DEFAULT_TEXT,
            "default_params": default_params(),
            "language": LANGUAGE,
            "status": status(),
            "voices": voices,
            "default_voice": voices[0]["id"] if voices else "",
            "history": history(),
        },
        "whisper": {
            "default_params": whisper_defaults(),
            "status": whisper_status(),
            "models": [{"id": option["id"], "name": option["name"]} for option in whisper_model_options()],
            "default_model": WHISPER_MODEL,
            "history": [public_whisper_item(item) for item in whisper_history()],
        },
        "chat": {
            "default_prompt": DEFAULT_CHAT_PROMPT,
            "backend": CHAT_BACKEND,
            "model": CHAT_MODEL,
            "history": [public_chat_turn(item) for item in chat_history()],
        },
    }


def parse_whisper_params(data: dict[str, object]) -> dict[str, object]:
    def pick(name: str) -> object:
        return data.get(f"whisper_{name}", data.get(name, DEFAULT_WHISPER_PARAMS[name]))

    return {
        "model": str(pick("model")).strip() or WHISPER_MODEL,
        "language": str(pick("language")).strip() or LANGUAGE,
        "temperature": parse_float_value(data, "whisper_temperature" if "whisper_temperature" in data else "temperature", float(DEFAULT_WHISPER_PARAMS["temperature"]), 0.0, 2.0),
        "prompt": str(pick("prompt")).strip(),
        "task": str(pick("task")).strip() or "transcribe",
    }


def whisper_api_path(task: str) -> str:
    return "/v1/audio/translations" if task == "translate" else "/v1/audio/transcriptions"


def whisper_request(base_url: str, files: dict[str, tuple[str, bytes, str]], data: dict[str, str]) -> dict[str, object]:
    task = data.get("task", "transcribe")
    response = requests.post(
        f"{base_url}{whisper_api_path(task)}",
        files=files,
        data={key: value for key, value in data.items() if key != "task"},
        timeout=600,
    )
    if not response.ok:
        raise RuntimeError(response.text.strip() or f"whisper.cpp returned {response.status_code}.")
    body = response.json()
    if not isinstance(body, dict):
        raise RuntimeError("whisper.cpp returned an invalid response.")
    return body


def whisper_transcribe_upload(uploaded_file, params: dict[str, object]) -> dict[str, object]:
    filename = secure_filename(uploaded_file.filename or "audio")
    suffix = Path(filename).suffix or ".webm"
    with NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        temp_path = Path(tmp.name)
        uploaded_file.save(temp_path)
    try:
        model = resolve_whisper_model(params.get("model"))
        params["model"] = model["id"]
        mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        payload = {
            "model": model["id"],
            "language": str(params["language"]),
            "temperature": str(params["temperature"]),
            "prompt": str(params["prompt"]),
        }
        task = str(params["task"]).strip() or "transcribe"
        result = whisper_request(
            model["base_url"],
            {"file": (filename, temp_path.read_bytes(), mime)},
            {**payload, "task": task},
        )
        result["filename"] = filename
        result["model"] = model["id"]
        result["params"] = params
        return result
    finally:
        temp_path.unlink(missing_ok=True)


def generate_reply(transcript: str, prompt: str | None = None) -> str:
    if CHAT_BACKEND == "openai" and OPENAI_API_KEY:
        messages = [
            {"role": "system", "content": prompt or DEFAULT_CHAT_PROMPT},
            {"role": "user", "content": transcript},
        ]
        response = requests.post(
            f"{CHAT_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"},
            json={"model": CHAT_MODEL, "messages": messages, "temperature": 0.4},
            timeout=120,
        )
        if response.ok:
            body = response.json()
            try:
                return body["choices"][0]["message"]["content"].strip()
            except (KeyError, IndexError, AttributeError) as exc:
                raise RuntimeError("OpenAI-compatible backend returned an invalid response.") from exc

    prompt_text = prompt or DEFAULT_CHAT_PROMPT
    if "?" in transcript:
        return f"{prompt_text} He entendido tu pregunta: {transcript}"
    return f"{prompt_text} He escuchado: {transcript}"


def synthesize_reply(
    *,
    text: str,
    voice_id: str,
    device: str,
    params: dict[str, object],
    prefix: str = "chat",
) -> dict[str, object]:
    reference = resolve_voice(voice_id)
    if not reference.exists():
        raise RuntimeError(f"{reference.name} is required for XTTS voice cloning.")

    tts = get_tts(device)
    started = time.perf_counter()
    wav = tts.tts(
        text=text,
        speaker_wav=str(reference),
        language=LANGUAGE,
        split_sentences=bool(params["split_text"]),
        num_beams=int(params["num_beams"]),
        **xtts_inference_kwargs(params),
    )
    inference_wall_seconds = time.perf_counter() - started
    sr = getattr(tts.synthesizer, "output_sample_rate", 24000)
    audio = np.asarray(wav)
    if audio.ndim > 1:
        audio = np.squeeze(audio)

    CHAT_OUTPUTS.mkdir(parents=True, exist_ok=True)
    filename = f"{int(time.time())}-{device}-{prefix}-{slugify(text)}-{uuid.uuid4().hex[:8]}.wav"
    out_path = CHAT_OUTPUTS / filename
    sf.write(out_path, audio, sr)
    generated_seconds = float(audio.shape[0]) / float(sr)
    result = {
        "model": MODEL,
        "device": device,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "text": text,
        "sample_rate": sr,
        "generated_seconds": generated_seconds,
        "inference_wall_seconds": inference_wall_seconds,
        "realtime_factor": inference_wall_seconds / generated_seconds if generated_seconds else None,
        "audio_per_wall_second": generated_seconds / inference_wall_seconds if inference_wall_seconds else None,
        "params": params,
        "voice": voice_id,
        "voice_path": str(reference),
        "path": str(out_path),
        "filename": filename,
        "audio_url": f"/audio/chat/{filename}",
    }
    out_path.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def unique_reference_path(filename: str) -> Path:
    safe_name = secure_filename(filename)
    if not safe_name:
        raise ValueError("Upload must have a valid filename.")
    suffix = Path(safe_name).suffix.lower()
    if suffix not in REFERENCE_EXTENSIONS:
        allowed = ", ".join(sorted(REFERENCE_EXTENSIONS))
        raise ValueError(f"Voice reference must be one of: {allowed}.")

    REFERENCES_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(safe_name).stem or "voice"
    candidate = REFERENCES_DIR / f"{stem}{suffix}"
    index = 1
    while candidate.exists():
        candidate = REFERENCES_DIR / f"{stem}-{index}{suffix}"
        index += 1
    return candidate


def generated_paths(filename: str) -> tuple[Path, Path]:
    name = Path(filename).name
    if not name:
        raise ValueError("Generated filename is required.")
    wav_path = WEB_OUTPUTS / name
    json_path = WEB_OUTPUTS / Path(name).with_suffix(".json").name
    if wav_path.parent != WEB_OUTPUTS or json_path.parent != WEB_OUTPUTS:
        raise ValueError("Invalid generated filename.")
    return wav_path, json_path


def generate_audio_response(stream_url_template: str):
    data = request_payload()
    text = str(data.get("text", "")).strip()
    device = normalize_device(str(data.get("device", "cpu")))
    mode = str(data.get("mode", "file"))
    selected_voice = str(data.get("voice", default_voice()))

    try:
        params = parse_generation_params(data)
        reference = resolve_voice(selected_voice)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    if not text:
        return jsonify({"error": "Enter text before generating audio."}), 400
    if not reference.exists():
        return jsonify({"error": f"{reference.name} is required for XTTS voice cloning."}), 500

    if mode == "stream":
        params["do_sample"] = True
        filename = f"{int(time.time())}-{device}-stream-{slugify(text)}-{uuid.uuid4().hex[:8]}.wav"
        _stream_jobs[filename] = {"text": text, "device": device, "params": params, "voice": selected_voice}
        return jsonify({"streaming": True, "filename": filename, "stream_url": stream_url_template.format(filename=filename)})

    try:
        tts = get_tts(device)
        started = time.perf_counter()
        wav = tts.tts(
            text=text,
            speaker_wav=str(reference),
            language=LANGUAGE,
            split_sentences=bool(params["split_text"]),
            num_beams=int(params["num_beams"]),
            **xtts_inference_kwargs(params),
        )
        inference_wall_seconds = time.perf_counter() - started
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    WEB_OUTPUTS.mkdir(parents=True, exist_ok=True)
    sr = getattr(tts.synthesizer, "output_sample_rate", 24000)
    audio = np.asarray(wav)
    if audio.ndim > 1:
        audio = np.squeeze(audio)

    filename = f"{int(time.time())}-{device}-{slugify(text)}-{uuid.uuid4().hex[:8]}.wav"
    out_path = WEB_OUTPUTS / filename
    sf.write(out_path, audio, sr)

    generated_seconds = float(audio.shape[0]) / float(sr)
    result = {
        "model": MODEL,
        "device": device,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "text": text,
        "sample_rate": sr,
        "generated_seconds": generated_seconds,
        "inference_wall_seconds": inference_wall_seconds,
        "realtime_factor": inference_wall_seconds / generated_seconds,
        "audio_per_wall_second": generated_seconds / inference_wall_seconds,
        "params": params,
        "voice": selected_voice,
        "voice_path": str(reference),
        "path": str(out_path),
    }
    out_path.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return jsonify({"result": public_result(result, filename), "history": history()})


def api_config():
    return jsonify({"default_text": DEFAULT_TEXT, "default_params": default_params(), "language": LANGUAGE})


def api_status():
    return jsonify(status())


def api_voices():
    return jsonify({"voices": voice_options(), "default_voice": default_voice()})


def api_upload_voice():
    uploaded = request.files.get("file")
    if uploaded is None:
        return jsonify({"error": "Choose a voice reference file to upload."}), 400

    try:
        destination = unique_reference_path(uploaded.filename or "")
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    uploaded.save(destination)
    voice = {"id": destination.relative_to(ROOT).as_posix(), "name": destination.relative_to(ROOT).as_posix()}
    return jsonify({"voice": voice, "voices": voice_options()}), 201


def api_history():
    return jsonify({"history": history()})


def api_generate():
    return generate_audio_response("/api/stream/{filename}")


def api_stream_audio(filename: str):
    filename = Path(filename).name
    job = _stream_jobs.get(filename)
    if job is None:
        abort(404)
    text = str(job["text"])
    device = normalize_device(str(job["device"]))
    params = dict(default_params())
    params.update(job.get("params", {}))
    selected_voice = str(job.get("voice", default_voice()))
    try:
        reference = resolve_voice(selected_voice)
    except ValueError as exc:
        abort(500, str(exc))
    if not reference.exists():
        abort(500, f"{reference.name} is required for XTTS voice cloning.")
    out_path = WEB_OUTPUTS / filename
    metadata_path = out_path.with_suffix(".json")
    sample_rate = 24000

    def generate_stream():
        started = time.perf_counter()
        generated_samples = 0
        WEB_OUTPUTS.mkdir(parents=True, exist_ok=True)

        try:
            yield stream_message({"type": "ready", "sample_rate": sample_rate})
            with _model_lock:
                model = get_xtts(device)
                gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(audio_path=str(reference))
                with sf.SoundFile(out_path, mode="w", samplerate=sample_rate, channels=1, subtype="PCM_16") as wav_file:
                    for chunk in model.inference_stream(
                        text,
                        LANGUAGE,
                        gpt_cond_latent,
                        speaker_embedding,
                        stream_chunk_size=int(params["stream_chunk_size"]),
                        overlap_wav_len=int(params["overlap_wav_len"]),
                        enable_text_splitting=bool(params["split_text"]),
                        **xtts_inference_kwargs(params),
                    ):
                        audio = chunk_to_float_array(chunk)
                        generated_samples += int(audio.shape[0])
                        wav_file.write(audio)
                        yield stream_message(
                            {
                                "type": "chunk",
                                "audio": base64.b64encode(audio.astype("<f4", copy=False).tobytes()).decode("ascii"),
                            }
                        )
        except Exception as exc:
            yield stream_message({"type": "error", "error": str(exc)})
            return

        inference_wall_seconds = time.perf_counter() - started
        generated_seconds = float(generated_samples) / float(sample_rate)
        result = {
            "model": MODEL,
            "device": device,
            "streaming": True,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "text": text,
            "sample_rate": sample_rate,
            "generated_seconds": generated_seconds,
            "inference_wall_seconds": inference_wall_seconds,
            "realtime_factor": inference_wall_seconds / generated_seconds if generated_seconds else None,
            "audio_per_wall_second": generated_seconds / inference_wall_seconds if inference_wall_seconds else None,
            "params": params,
            "voice": selected_voice,
            "voice_path": str(reference),
            "path": str(out_path),
        }
        metadata_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        _stream_jobs.pop(filename, None)
        yield stream_message({"type": "done", "result": public_result(result, filename)})

    return Response(
        stream_with_context(generate_stream()),
        mimetype="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def api_delete_generated(filename: str):
    try:
        wav_path, json_path = generated_paths(filename)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    deleted: list[str] = []
    for path in (wav_path, json_path):
        if path.exists():
            path.unlink()
            deleted.append(path.name)
    if not deleted:
        return jsonify({"error": "Generated file was not found."}), 404
    return jsonify({"deleted": deleted, "history": history()})


@app.get("/api/lab/bootstrap")
def api_lab_bootstrap():
    return jsonify(lab_bootstrap())


@app.post("/api/lab/voices")
def api_lab_upload_voice():
    return api_upload_voice()


@app.post("/api/lab/generations")
def api_lab_generations():
    return generate_audio_response("/api/lab/generations/{filename}/stream")


@app.get("/api/lab/generations/<path:filename>/stream")
def api_lab_stream_audio(filename: str):
    return api_stream_audio(filename)


@app.delete("/api/lab/generations/<path:filename>")
def api_lab_delete_generated(filename: str):
    return api_delete_generated(filename)


@app.get("/api/lab/history")
def api_lab_history():
    history_type = str(request.args.get("type", "all"))
    payload: dict[str, object] = {}
    if history_type in {"all", "generations"}:
        payload["generations"] = history()
    if history_type in {"all", "transcriptions"}:
        payload["transcriptions"] = [public_whisper_item(item) for item in whisper_history()]
    if history_type in {"all", "turns"}:
        payload["turns"] = [public_chat_turn(item) for item in chat_history()]
    if not payload:
        return jsonify({"error": "History type must be generations, transcriptions, turns, or all."}), 400
    return jsonify(payload)


@app.post("/api/lab/transcriptions")
def api_lab_transcriptions():
    uploaded = request.files.get("audio") or request.files.get("file")
    if uploaded is None:
        return jsonify({"error": "Choose an audio file to transcribe."}), 400
    try:
        params = parse_whisper_params(request.form.to_dict())
        result = whisper_transcribe_upload(uploaded, params)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
    filename = f"{int(time.time())}-whisper-{slugify(str(result.get('text', '')))}-{uuid.uuid4().hex[:8]}"
    payload = {
        "model": result.get("model", params["model"]),
        "text": str(result.get("text", "")).strip(),
        "params": params,
        "filename": filename,
        "source_name": result.get("filename"),
        "created_at": time.time(),
    }
    WHISPER_OUTPUTS.mkdir(parents=True, exist_ok=True)
    (WHISPER_OUTPUTS / f"{filename}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    output = public_whisper_item(payload)
    output["history"] = [public_whisper_item(item) for item in whisper_history()]
    return jsonify(output)


@app.post("/api/lab/turns")
def api_lab_turns():
    uploaded = request.files.get("audio") or request.files.get("file")
    data = request.form.to_dict()
    transcript = str(data.get("text", "")).strip()
    whisper_params = parse_whisper_params(data)
    if uploaded is not None:
        try:
            whisper_result = whisper_transcribe_upload(uploaded, whisper_params)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500
        transcript = str(whisper_result.get("text", "")).strip()
    else:
        whisper_result = {
            "text": transcript,
            "params": whisper_params,
            "model": whisper_params["model"],
        }

    if not transcript:
        return jsonify({"error": "Provide an audio clip or typed message."}), 400

    chat_prompt = str(data.get("chat_prompt", DEFAULT_CHAT_PROMPT)).strip() or DEFAULT_CHAT_PROMPT
    try:
        reply_text = str(data.get("reply", "")).strip() or generate_reply(transcript, chat_prompt)
        xtts_params = parse_generation_params(data)
        voice = str(data.get("voice", default_voice()))
        device = normalize_device(str(data.get("device", "cpu")))
        audio_result = synthesize_reply(
            text=reply_text,
            voice_id=voice,
            device=device,
            params=xtts_params,
            prefix="turn",
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    turn = {
        "model": CHAT_MODEL,
        "backend": CHAT_BACKEND,
        "prompt": chat_prompt,
        "transcript": transcript,
        "reply": reply_text,
        "whisper": public_whisper_item(whisper_result),
        "xtts": audio_result,
        "created_at": time.time(),
    }
    CHAT_OUTPUTS.mkdir(parents=True, exist_ok=True)
    filename = Path(str(audio_result["filename"])).with_suffix(".json").name
    (CHAT_OUTPUTS / filename).write_text(json.dumps(turn, indent=2), encoding="utf-8")
    turn["history"] = [public_chat_turn(item) for item in chat_history()]
    return jsonify(turn)


@app.route("/api/<path:path>", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
def api_unknown(path: str):
    return jsonify({"error": "Use the unified Voice Lab API under /api/lab."}), 404


@app.get("/audio/<path:filename>")
def audio_file(filename: str):
    return send_from_directory(WEB_OUTPUTS, Path(filename).name, mimetype="audio/wav")


@app.get("/audio/chat/<path:filename>")
def chat_audio_file(filename: str):
    return send_from_directory(CHAT_OUTPUTS, Path(filename).name, mimetype="audio/wav")


def api_whisper_config():
    default_model = resolve_whisper_model(WHISPER_MODEL)
    return jsonify(
        {
            "default_params": whisper_defaults(),
            "base_url": default_model["base_url"],
            "model": default_model["id"],
            "models": [{"id": option["id"], "name": option["name"]} for option in whisper_model_options()],
        }
    )


def api_whisper_status():
    reachable = False
    error: str | None = None
    default_model = resolve_whisper_model(WHISPER_MODEL)
    try:
        response = requests.get(default_model["base_url"], timeout=5)
        reachable = response.status_code < 500
    except requests.RequestException as exc:
        error = str(exc)
    return jsonify(
        {
            "base_url": default_model["base_url"],
            "model": default_model["id"],
            "models": [{"id": option["id"], "name": option["name"]} for option in whisper_model_options()],
            "reachable": reachable,
            "error": error,
        }
    )


def api_whisper_transcribe():
    uploaded = request.files.get("audio") or request.files.get("file")
    if uploaded is None:
        return jsonify({"error": "Choose an audio file to transcribe."}), 400
    try:
        params = parse_whisper_params(request.form.to_dict())
        result = whisper_transcribe_upload(uploaded, params)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
    filename = f"{int(time.time())}-whisper-{slugify(str(result.get('text', '')))}-{uuid.uuid4().hex[:8]}"
    payload = {
        "model": result.get("model", params["model"]),
        "base_url": resolve_whisper_model(params["model"])["base_url"],
        "text": str(result.get("text", "")).strip(),
        "params": params,
        "filename": filename,
        "source_name": result.get("filename"),
        "created_at": time.time(),
    }
    WHISPER_OUTPUTS.mkdir(parents=True, exist_ok=True)
    (WHISPER_OUTPUTS / f"{filename}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    payload["history"] = whisper_history()
    return jsonify(payload)


def api_whisper_history():
    return jsonify({"history": whisper_history()})


def api_chat_config():
    return jsonify(
        {
            "default_prompt": DEFAULT_CHAT_PROMPT,
            "backend": CHAT_BACKEND,
            "model": CHAT_MODEL,
            "base_url": CHAT_BASE_URL if CHAT_BACKEND == "openai" else None,
        }
    )


def api_chat_history():
    return jsonify({"history": chat_history()})


def api_chat_turn():
    uploaded = request.files.get("audio") or request.files.get("file")
    data = request.form.to_dict()
    transcript = str(data.get("text", "")).strip()
    whisper_params = parse_whisper_params(data)
    if uploaded is not None:
        try:
            whisper_result = whisper_transcribe_upload(uploaded, whisper_params)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500
        transcript = str(whisper_result.get("text", "")).strip()
    else:
        whisper_result = {
            "text": transcript,
            "params": whisper_params,
            "model": whisper_params["model"],
            "base_url": resolve_whisper_model(whisper_params["model"])["base_url"],
        }

    if not transcript:
        return jsonify({"error": "Provide an audio clip or typed message."}), 400

    chat_prompt = str(data.get("chat_prompt", DEFAULT_CHAT_PROMPT)).strip() or DEFAULT_CHAT_PROMPT
    try:
        reply_text = str(data.get("reply", "")).strip() or generate_reply(transcript, chat_prompt)
        xtts_params = parse_generation_params(data)
        voice = str(data.get("voice", default_voice()))
        device = normalize_device(str(data.get("device", "cpu")))
        audio_result = synthesize_reply(
            text=reply_text,
            voice_id=voice,
            device=device,
            params=xtts_params,
            prefix="turn",
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    turn = {
        "model": CHAT_MODEL,
        "backend": CHAT_BACKEND,
        "prompt": chat_prompt,
        "transcript": transcript,
        "reply": reply_text,
        "whisper": whisper_result,
        "xtts": audio_result,
        "created_at": time.time(),
    }
    CHAT_OUTPUTS.mkdir(parents=True, exist_ok=True)
    filename = Path(str(audio_result["filename"])).with_suffix(".json").name
    (CHAT_OUTPUTS / filename).write_text(json.dumps(turn, indent=2), encoding="utf-8")
    turn["history"] = chat_history()
    return jsonify(turn)


@app.get("/")
@app.get("/<path:path>")
def frontend(path: str = ""):
    if FRONTEND_DIST.exists():
        requested = FRONTEND_DIST / path
        if path and requested.exists() and requested.is_file():
            return send_from_directory(FRONTEND_DIST, path)
        return send_from_directory(FRONTEND_DIST, "index.html")
    return jsonify(
        {
            "message": "Voice Lab API is running. Build the React app with `cd frontend && npm run build`.",
            "api": ["/api/lab/bootstrap", "/api/lab/generations", "/api/lab/transcriptions", "/api/lab/turns"],
        }
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    app.run(host="0.0.0.0", port=port, threaded=True)
