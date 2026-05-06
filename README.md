# Voice Lab

This workspace compares high-quality speech systems that explicitly support Spanish and combines them into one compose-based lab.

Selected models:

- `XTTS-v2` from Coqui
- `F5-Spanish` from the F5-TTS project
- `Bark` from Suno
- `MeloTTS` from MyShell
- `Fish Speech` is documented as the strongest open-source candidate, but the current machine only has a GTX 1060 6GB, while the Fish docs recommend at least 24GB VRAM for S2 inference.
- `whisper.cpp` is used for local speech-to-text in the integrated chat path, with selectable `small`, `medium`, `large-v3`, and `large-v3-turbo` models in the UI.

The repo keeps the setup intentionally small:

- `prompts/es_latam.json` holds the test prompts.
- `scripts/common.py` contains shared audio helpers.
- `scripts/*.py` are simple standalone runners.

The runners are meant to be executed inside a Python 3.11 Docker environment, because the host Python is 3.14 and does not ship `pip` or `venv`.

Use two installs:

- `requirements-melo.txt` for generating the Spanish reference clip with MeloTTS.
- `requirements.txt` for the core comparison stack: XTTS-v2, F5-Spanish, and Bark.

Recommended run order:

1. `scripts/make_reference.py`
2. `scripts/melo_test.py`
3. `scripts/xtts_test.py`
4. `scripts/f5_spanish_test.py`
5. `scripts/bark_test.py`

Fish Speech is kept as a skip-check until a machine with at least 24GB VRAM is available.

## Compose Stack

Bring up the full lab with a single command:

```bash
docker compose up --build
```

This starts:

- the React frontend and Flask orchestration app on `http://127.0.0.1:7860`
- whisper.cpp as internal compose services consumed by the Flask gateway

The app image is built from this repo. The default stack starts `small` and `medium` whisper services and uses downloaded ggml models from `./whisper-models`. The `large-v3` and `large-v3-turbo` services are available under the `large` compose profile because loading all four models at once can exhaust 6GB GPUs. Browser traffic should go through the single Flask origin on port `7860`; whisper ports are not published to the host in the default compose stack.

To activate the large services, free VRAM first, then run:

```bash
docker compose stop whisper-small whisper-medium
docker compose --profile large up -d whisper-large-v3 whisper-large-v3-turbo
```

## Product Surface

The frontend is one product with three sections:

- `XTTS` for voice cloning, streaming, uploads, deletes, and parameter testing
- `whisper.cpp` for file transcription and transcription parameter exploration
- `Bidirectional Chat` for mic/text input, whisper transcription, reply generation, and XTTS synthesis

The integrated chat uses a local reply backend by default. If you want an external text backend, set `CHAT_BACKEND=openai` plus `OPENAI_API_KEY` and `OPENAI_BASE_URL`.

## XTTS Web UI

The XTTS interface is part of the shared React/Vite frontend backed by the Flask gateway in `scripts/xtts_web.py`.

Install and build the frontend assets:

```bash
cd frontend
npm install
npm run build
cd ..
```

Open `http://127.0.0.1:7860`. Generated WAV files are saved in `outputs/xtts/web`.

The XTTS section has two generation modes:

- `Generate File` waits for XTTS to finish, then returns a complete WAV.
- `Stream` uses XTTS-v2's lower-level `inference_stream` API and plays streamed PCM chunks with the browser Web Audio API while inference is still running. The streamed audio is also written to `outputs/xtts/web` as a complete WAV when finished.

Voice references can be uploaded from the UI. Uploaded `.wav`, `.mp3`, and `.flac` files are saved under `references/` and appear in the voice selector. The original root `reference.wav` remains available.

Generated files can be deleted from the UI. Deleting a generated item removes both its `.wav` file and matching `.json` metadata file.

For frontend development, run the Flask app on port `7860`, then start Vite in another terminal:

```bash
cd frontend
npm run dev
```

Open `http://127.0.0.1:5173`. Vite proxies `/api/lab` and `/audio` requests to Flask.

## Whisper Section

The whisper.cpp section transcribes uploaded `.wav`, `.mp3`, `.flac`, `.webm`, and `.ogg` clips through the Flask gateway. Parameters exposed in the UI are forwarded to the selected internal whisper.cpp service. The STT tab also shows browser-side response time measured from request start through JSON parsing; this is a front-end request metric, not backend inference timing.

## Chat Section

The chat section records or accepts typed input, sends audio through the same gateway to whisper.cpp, generates a reply, and synthesizes the reply with XTTS. The default reply backend is local and deterministic, which keeps the compose stack self-contained. You can switch to an OpenAI-compatible backend through environment variables if you want a smarter conversational layer.
