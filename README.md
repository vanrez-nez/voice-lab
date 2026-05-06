# Voice Lab

Voice Lab is a Docker Compose demo for Spanish speech workflows. It provides a
single browser UI for:

- STT: microphone or audio-file transcription through whisper.cpp
- TTS: XTTS-v2 voice cloning with file and streaming playback modes
- Chat: microphone or text input, STT transcription, reply generation, and XTTS synthesis
- Frontend: a React/Vite app served by the Flask gateway

The current checked-in setup is GPU-first. CPU mode is supported by the app and
whisper entrypoints, but the Compose file must be adjusted before running on a
CPU-only host.

## Requirements

Required for all setups:

- Docker Engine with Docker Compose v2
- Git
- At least 20 GB free disk space for images, Python packages, XTTS cache,
  whisper models, and generated outputs
- Port `7860` available on the host

Required for the default GPU setup:

- NVIDIA GPU
- Current NVIDIA host driver with CUDA 12.x container compatibility
- NVIDIA Container Toolkit configured for Docker
- Enough VRAM for the selected models

The default Compose file builds:

- `voice-lab:app` from `Dockerfile`, target `runtime-gpu`
- `voice-lab:whisper-cuda` from `Dockerfile.whisper-cuda`

The app image installs PyTorch from the CUDA 12.6 wheel index. The CPU target
installs PyTorch from the CPU wheel index. Avoid changing dependency versions or
switching libraries to solve setup issues unless the Dockerfile itself is being
intentionally updated.

## Quick Start

From the repository root:

```bash
docker compose -f compose.yml up --build
```

Open:

```text
http://127.0.0.1:7860
```

The default stack starts:

- Flask gateway and React frontend on host port `7860`
- `whisper-small`
- `whisper-medium`

Whisper services are internal Compose services. They are not published to the
host; browser traffic goes through the Flask gateway.

Stop the stack:

```bash
docker compose -f compose.yml down
```

## GPU And CPU Flags

The runtime is controlled by a small set of Compose settings and environment
variables.

GPU app settings:

```yaml
build:
  target: runtime-gpu
gpus: all
environment:
  XTTS_DEVICE: gpu
```

CPU app settings:

```yaml
build:
  target: runtime-base
environment:
  XTTS_DEVICE: cpu
```

GPU whisper settings:

```yaml
gpus: all
environment:
  WHISPER_DEVICE: gpu
  WHISPER_DEVICE_ID: "0"
```

CPU whisper settings:

```yaml
environment:
  WHISPER_DEVICE: cpu
```

For CPU-only hosts, edit `compose.yml` or keep a local override that makes these
changes:

- Change the `app` build target from `runtime-gpu` to `runtime-base`.
- Remove `gpus: all` from `app` and all whisper services.
- Set `XTTS_DEVICE: cpu` on `app`.
- Set `WHISPER_DEVICE: cpu` on each whisper service you run.
- Leave the dependency versions unchanged.

CPU mode is useful for setup validation, but it will be much slower for XTTS and
large STT models.

## STT Models

The STT tab exposes the configured whisper.cpp services in the model selector.
The current configuration advertises:

- `small`
- `medium`
- `large-v3`
- `large-v3-turbo`

The default running services are:

- `whisper-small`
- `whisper-medium`

The large model services are defined under the `large` Compose profile because
loading every model at once can exhaust smaller GPUs.

To run the large models instead of the default small and medium services:

```bash
docker compose -f compose.yml stop whisper-small whisper-medium
docker compose -f compose.yml --profile large up -d whisper-large-v3 whisper-large-v3-turbo
```

The Flask app discovers selectable STT models from `WHISPER_MODELS`:

```text
small=http://whisper-small:8080,medium=http://whisper-medium:8080,large-v3=http://whisper-large-v3:8080,large-v3-turbo=http://whisper-large-v3-turbo:8080
```

Only models with a running matching service will work. If the frontend shows a
model but requests fail with a service name resolution error, start that service
or remove it from `WHISPER_MODELS`.

Model files are stored in:

```text
./whisper-models
```

If `ggml-<model>.bin` is missing, `scripts/whisper_entrypoint.sh` downloads it
when the whisper service starts.

Approximate model file sizes:

- `small`: about 466 MB
- `medium`: about 1.5 GB
- `large-v3`: about 3.1 GB
- `large-v3-turbo`: about 1.6 GB

The STT tab also shows a browser-side response-time measurement. This measures
frontend request time from fetch start through response parsing. It does not
measure backend inference time inside whisper.cpp.

## TTS

The TTS tab uses XTTS-v2 through:

```text
scripts/xtts_web.py
```

The default model is:

```text
tts_models/multilingual/multi-dataset/xtts_v2
```

Model files are cached in the mounted directory:

```text
.tts-cache
```

The default voice reference is:

```text
reference.wav
```

Uploaded `.wav`, `.mp3`, and `.flac` voice references are stored in:

```text
references/
```

Generated TTS files are stored in:

```text
outputs/xtts/web
```

The UI supports:

- File mode: waits for synthesis to finish and returns a WAV file.
- Stream mode: plays PCM chunks while XTTS is generating and saves the completed WAV.

## Chat

The Chat tab combines the same STT and TTS paths:

1. Transcribe microphone input with the selected whisper model, or accept typed text.
2. Generate a short reply.
3. Synthesize the reply through XTTS.

By default, chat uses the local deterministic backend:

```yaml
CHAT_BACKEND: local
CHAT_MODEL: gpt-4o-mini
```

To use an OpenAI-compatible chat backend, set:

```yaml
CHAT_BACKEND: openai
OPENAI_API_KEY: your_api_key
OPENAI_BASE_URL: https://api.openai.com/v1
CHAT_MODEL: gpt-4o-mini
```

`CHAT_BASE_URL` can also be used directly. If both are present,
`CHAT_BASE_URL` takes precedence over `OPENAI_BASE_URL`.

Chat turn metadata and audio are stored in:

```text
outputs/chat
```

## Frontend Development

Build frontend assets:

```bash
cd frontend
npm install
npm run build
cd ..
```

For frontend development, keep the Flask app running on port `7860`, then start
Vite:

```bash
cd frontend
npm run dev
```

Open:

```text
http://127.0.0.1:5173
```

Vite proxies `/api/lab` and `/audio` requests to Flask.

## Useful Commands

Build without starting containers:

```bash
docker compose -f compose.yml build
```

Start existing images:

```bash
docker compose -f compose.yml up
```

Start in the background:

```bash
docker compose -f compose.yml up -d
```

View logs:

```bash
docker compose -f compose.yml logs -f app
docker compose -f compose.yml logs -f whisper-small
```

Rebuild only the app image:

```bash
docker compose -f compose.yml build app
```

Rebuild only the whisper image:

```bash
docker compose -f compose.yml build whisper-small
```

Remove containers while keeping generated files and model caches:

```bash
docker compose -f compose.yml down
```

## Troubleshooting

If the frontend cannot reach a selected STT model:

- Confirm the matching whisper service is running.
- Confirm `WHISPER_MODELS` points to the correct Compose service name.
- Large-profile services are not started unless `--profile large` is used.

If Docker fails while reinstalling PyTorch:

- Check disk space first.
- Clean unused Docker images and build cache if needed.
- Do not solve this by switching libraries or changing dependency versions
  unless that is the intended change.

If GPU startup fails:

- Run `nvidia-smi` on the host.
- Confirm NVIDIA Container Toolkit is installed.
- Confirm Docker can run GPU containers.
- Use CPU settings only if this host is intentionally CPU-only.

If XTTS streaming says model files are missing:

- Generate one normal file-mode TTS sample first so the XTTS cache is populated.
- Confirm `.tts-cache` is mounted into `/root/.local/share/tts`.

## Project Layout

- `compose.yml`: app and whisper service wiring
- `Dockerfile`: Flask/XTTS/frontend app image with CPU and GPU targets
- `Dockerfile.whisper-cuda`: whisper.cpp CUDA image
- `requirements.app.txt`: Python dependencies for the current app
- `scripts/xtts_web.py`: Flask gateway, XTTS orchestration, STT routing, chat flow
- `scripts/whisper_entrypoint.sh`: whisper.cpp model download and server startup
- `frontend/`: React/Vite UI
- `reference.wav`: default voice reference
- `.tts-cache/`: generated XTTS model cache, ignored by Git
- `whisper-models/`: downloaded whisper.cpp model files, ignored by Git
- `outputs/`: generated STT, TTS, and chat artifacts, ignored by Git
- `references/`: uploaded voice references, ignored by Git

## Git-Ignored Runtime Data

The repository ignores generated and local-only data, including:

- Docker/build caches
- Python and Node caches
- `frontend/dist`
- `.tts-cache`
- `whisper-models`
- `outputs`
- `references`
- local environment files
