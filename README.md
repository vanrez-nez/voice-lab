# Voice Lab

Voice Lab is a compose-based workspace for Spanish speech workflows:

- `STT`: browser microphone or file transcription through whisper.cpp
- `TTS`: XTTS-v2 voice cloning with file and streaming playback modes
- `Chat`: microphone or text input, STT transcription, reply generation, and XTTS synthesis
- `Frontend`: a React/Vite UI served by the Flask gateway

## Compose Stack

Start the default stack:

```bash
docker compose up --build
```

Open `http://127.0.0.1:7860`.

The default stack starts:

- the Flask gateway and React app on port `7860`
- `whisper-small`
- `whisper-medium`

The app routes browser traffic through the Flask gateway. Whisper services are internal compose services and are not published to the host.

## STT Models

The STT tab exposes the configured whisper.cpp models in the model selector. The default compose stack exposes:

- `small`
- `medium`
- `large-v3`
- `large-v3-turbo`

The default running services are `small` and `medium`. The large model services are defined under the `large` compose profile because loading all models at once can exhaust 6GB GPUs.

To activate large models, stop the smaller services first:

```bash
docker compose stop whisper-small whisper-medium
docker compose --profile large up -d whisper-large-v3 whisper-large-v3-turbo
```

Model files are stored in `./whisper-models` and mounted into the whisper containers. If a configured model file is missing, `scripts/whisper_entrypoint.sh` downloads it on service startup.

The STT tab also shows a browser-side response measurement. This measures front-end request time from fetch start through JSON parsing; it is not backend inference timing.

## TTS

The TTS tab uses XTTS-v2 through `scripts/xtts_web.py`.

Default voice cloning uses root `reference.wav`. Uploaded `.wav`, `.mp3`, and `.flac` references are saved under `references/` and appear in the voice selector.

Generated TTS files are saved under `outputs/xtts/web`. The UI supports:

- `File`: waits for synthesis to finish and returns a WAV
- `Stream`: plays PCM chunks in the browser while XTTS is generating and saves the completed WAV

## Chat

The Chat tab combines the same STT and TTS paths:

1. Transcribe microphone input with the selected whisper model, or accept typed text.
2. Generate a short reply with the configured chat backend.
3. Synthesize the reply through XTTS.

The default chat backend is local and deterministic. To use an OpenAI-compatible backend, set:

```bash
CHAT_BACKEND=openai
OPENAI_API_KEY=...
OPENAI_BASE_URL=...
CHAT_MODEL=...
```

## Frontend Development

Build the frontend assets:

```bash
cd frontend
npm install
npm run build
cd ..
```

For frontend development, run Flask on port `7860`, then start Vite:

```bash
cd frontend
npm run dev
```

Open `http://127.0.0.1:5173`. Vite proxies `/api/lab` and `/audio` requests to Flask.

## Project Layout

- `scripts/xtts_web.py`: Flask gateway, XTTS orchestration, STT routing, chat flow
- `scripts/whisper_entrypoint.sh`: whisper.cpp model download and server startup
- `frontend/`: React/Vite UI
- `Dockerfile`: app image
- `Dockerfile.whisper-cuda`: whisper.cpp CUDA image
- `compose.yml`: app and whisper service wiring
- `requirements.app.txt`: Python dependencies for the current app

Generated outputs, downloaded models, uploaded references, frontend build output, and local caches are ignored by Git.
