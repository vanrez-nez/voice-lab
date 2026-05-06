import React from "react";
import { createRoot } from "react-dom/client";
import { Bot, Download, Languages, Mic, Play, Radio, RefreshCw, Timer, Trash2, Upload } from "lucide-react";
import { base64ToFloat32, PcmStreamPlayer, PushToTalkRecorder, WaveAudioPlayer } from "./audio";
import "./styles.css";

type Voice = {
  id: string;
  name: string;
};

type WhisperModel = {
  id: string;
  name: string;
};

type Status = {
  device: string;
  cuda_available: boolean;
  cuda_device?: string | null;
  default_device: "cpu" | "gpu";
};

type Params = {
  temperature: number;
  length_penalty: number;
  repetition_penalty: number;
  top_k: number;
  top_p: number;
  do_sample: boolean;
  num_beams: number;
  speed: number;
  split_text: boolean;
  stream_chunk_size: number;
  overlap_wav_len: number;
  hf_generate_kwargs: string;
};

type GeneratedItem = {
  filename: string;
  audio_url: string;
  device: string;
  text: string;
  sample_rate?: number;
  generated_seconds?: number;
  inference_wall_seconds?: number;
  realtime_factor?: number | null;
  audio_per_wall_second?: number | null;
  streaming?: boolean;
  voice?: string;
  params?: Params;
};

type StreamStart = {
  streaming: true;
  filename: string;
  stream_url: string;
};

type GenerateResponse = {
  result?: GeneratedItem;
  history?: GeneratedItem[];
};

type WhisperParams = {
  model: string;
  language: string;
  temperature: number;
  prompt: string;
  task: "transcribe" | "translate";
};

type WhisperConfig = {
  default_params: WhisperParams;
  status: {
    label: string;
    model: string;
    models?: WhisperModel[];
    default_model?: string;
    reachable: boolean;
    device?: string;
    gpu_enabled?: boolean;
    error?: string | null;
  };
  models?: WhisperModel[];
  default_model?: string;
};

type WhisperItem = {
  filename: string;
  text: string;
  model: string;
  params: WhisperParams;
  source_name?: string;
  created_at?: number;
  response_wall_seconds?: number;
};

type ChatConfig = {
  default_prompt: string;
  backend: string;
  model: string;
};

type ChatTurn = {
  transcript: string;
  reply: string;
  prompt: string;
  backend: string;
  xtts: GeneratedItem;
  whisper: WhisperItem | Record<string, unknown>;
  created_at?: number;
};

type Bootstrap = {
  xtts: {
    default_text: string;
    default_params: Params;
    language: string;
    status: Status;
    voices: Voice[];
    default_voice: string;
    history: GeneratedItem[];
  };
  whisper: WhisperConfig & {
    history: WhisperItem[];
  };
  chat: ChatConfig & {
    history: ChatTurn[];
  };
};

type LabHistory = {
  generations?: GeneratedItem[];
  transcriptions?: WhisperItem[];
  turns?: ChatTurn[];
};

type TabId = "chat" | "stt" | "tts";

const defaultWhisperParams: WhisperParams = {
  model: "small",
  language: "es",
  temperature: 0,
  prompt: "",
  task: "transcribe",
};

const defaultParams: Params = {
  temperature: 0.65,
  length_penalty: 1.0,
  repetition_penalty: 10.0,
  top_k: 50,
  top_p: 0.75,
  do_sample: false,
  num_beams: 1,
  speed: 1.0,
  split_text: true,
  stream_chunk_size: 40,
  overlap_wav_len: 2048,
  hf_generate_kwargs: "{}",
};

async function jsonRequest<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(body.error || "Request failed.");
  }
  return body as T;
}

function numberValue(value: string, fallback: number) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function formatSeconds(value?: number) {
  return typeof value === "number" ? `${value.toFixed(2)} s` : "live";
}

function formatModelName(models: WhisperModel[] | undefined, modelId: string) {
  return models?.find((model) => model.id === modelId)?.name || modelId;
}

function App() {
  const [activeTab, setActiveTab] = React.useState<TabId>("chat");
  const [status, setStatus] = React.useState<Status | null>(null);
  const [voices, setVoices] = React.useState<Voice[]>([]);
  const [history, setHistory] = React.useState<GeneratedItem[]>([]);
  const [whisperConfig, setWhisperConfig] = React.useState<WhisperConfig | null>(null);
  const [whisperHistory, setWhisperHistory] = React.useState<WhisperItem[]>([]);
  const [chatConfig, setChatConfig] = React.useState<ChatConfig | null>(null);
  const [chatHistory, setChatHistory] = React.useState<ChatTurn[]>([]);
  const [text, setText] = React.useState("Hola. Esta es una prueba de voz en espanol latino.");
  const [voice, setVoice] = React.useState("");
  const [device, setDevice] = React.useState<"cpu" | "gpu">("cpu");
  const [mode, setMode] = React.useState<"file" | "stream">("file");
  const [params, setParams] = React.useState<Params>(defaultParams);
  const [whisperParams, setWhisperParams] = React.useState<WhisperParams>(defaultWhisperParams);
  const [whisperFileName, setWhisperFileName] = React.useState("");
  const [whisperText, setWhisperText] = React.useState("");
  const [chatPrompt, setChatPrompt] = React.useState("");
  const [chatText, setChatText] = React.useState("");
  const [chatTranscript, setChatTranscript] = React.useState("");
  const [chatReply, setChatReply] = React.useState("");
  const [latest, setLatest] = React.useState<GeneratedItem | null>(null);
  const [latestWhisper, setLatestWhisper] = React.useState<WhisperItem | null>(null);
  const [latestChat, setLatestChat] = React.useState<ChatTurn | null>(null);
  const [whisperResponseSeconds, setWhisperResponseSeconds] = React.useState<number | null>(null);
  const [whisperPreviewBlob, setWhisperPreviewBlob] = React.useState<Blob | null>(null);
  const [whisperUploadUrl, setWhisperUploadUrl] = React.useState("");
  const [error, setError] = React.useState("");
  const [uploading, setUploading] = React.useState(false);
  const [whisperTranscribing, setWhisperTranscribing] = React.useState(false);
  const [chatGenerating, setChatGenerating] = React.useState(false);
  const [generating, setGenerating] = React.useState(false);
  const [streamStatus, setStreamStatus] = React.useState("");
  const initialized = React.useRef(false);

  const refresh = React.useCallback(async () => {
    const data = await jsonRequest<Bootstrap>("/api/lab/bootstrap");
    setText((current) => current || data.xtts.default_text);
    if (!initialized.current) {
      setParams(data.xtts.default_params);
      setWhisperParams(data.whisper.default_params);
      setChatPrompt(data.chat.default_prompt);
      initialized.current = true;
    }
    setStatus(data.xtts.status);
    setDevice(data.xtts.status.default_device);
    setVoices(data.xtts.voices);
    setVoice((current) => current || data.xtts.default_voice);
    setHistory(data.xtts.history);
    setWhisperConfig(data.whisper);
    setWhisperHistory(data.whisper.history);
    setChatConfig(data.chat);
    setChatHistory(data.chat.history);
    setChatPrompt((current) => current || data.chat.default_prompt);
  }, []);

  React.useEffect(() => {
    refresh().catch((caught) => setError(caught.message));
  }, [refresh]);

  React.useEffect(() => {
    if (mode === "stream" && !params.do_sample) {
      setParam("do_sample", true);
    }
  }, [mode, params.do_sample]);

  React.useEffect(() => {
    return () => {
      if (whisperUploadUrl) {
        URL.revokeObjectURL(whisperUploadUrl);
      }
    };
  }, [whisperUploadUrl]);

  function setParam<K extends keyof Params>(key: K, value: Params[K]) {
    setParams((current) => ({ ...current, [key]: value }));
  }

  const whisperModels = whisperConfig?.models || whisperConfig?.status.models || [{ id: whisperParams.model, name: whisperParams.model }];

  async function uploadVoice(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setError("");
    try {
      const data = new FormData();
      data.append("file", file);
      const result = await jsonRequest<{ voice: Voice; voices: Voice[] }>("/api/lab/voices", {
        method: "POST",
        body: data,
      });
      setVoices(result.voices);
      setVoice(result.voice.id);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Upload failed.");
    } finally {
      setUploading(false);
      event.target.value = "";
    }
  }

  async function generate() {
    setGenerating(true);
    setError("");
    setStreamStatus("");
    try {
      const payload = { text, voice, device, mode, ...params };
      const response = await jsonRequest<GenerateResponse | StreamStart>("/api/lab/generations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if ("stream_url" in response) {
        await playStream(response.stream_url);
      } else {
        setLatest(response.result || null);
        setHistory(response.history || []);
      }
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Generation failed.");
    } finally {
      setGenerating(false);
    }
  }

  async function transcribeWhisper(file: File) {
    setWhisperTranscribing(true);
    setError("");
    setWhisperResponseSeconds(null);
    try {
      const form = new FormData();
      form.append("audio", file);
      form.append("model", whisperParams.model);
      form.append("language", whisperParams.language);
      form.append("temperature", String(whisperParams.temperature));
      form.append("prompt", whisperParams.prompt);
      form.append("task", whisperParams.task);
      const started = performance.now();
      const result = await jsonRequest<WhisperItem & { history?: WhisperItem[] }>("/api/lab/transcriptions", {
        method: "POST",
        body: form,
      });
      const responseWallSeconds = (performance.now() - started) / 1000;
      setWhisperResponseSeconds(responseWallSeconds);
      const timedResult = { ...result, response_wall_seconds: responseWallSeconds };
      setWhisperText(result.text || "");
      setLatestWhisper(timedResult);
      if (result.history) {
        setWhisperHistory(result.history);
      } else {
        const historyData = await jsonRequest<LabHistory>("/api/lab/history?type=transcriptions");
        setWhisperHistory(historyData.transcriptions || []);
      }
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Transcription failed.");
    } finally {
      setWhisperTranscribing(false);
    }
  }

  const transcribeMicRecording = React.useCallback(
    async (file: File) => {
      setWhisperPreviewBlob(file);
      setWhisperUploadUrl((current) => {
        if (current) URL.revokeObjectURL(current);
        return "";
      });
      setWhisperFileName(file.name);
      await transcribeWhisper(file);
    },
    [whisperParams],
  );

  function previewUploadedWhisperFile(file: File) {
    setWhisperPreviewBlob(null);
    setWhisperFileName(file.name);
    setWhisperUploadUrl((current) => {
      if (current) URL.revokeObjectURL(current);
      return URL.createObjectURL(file);
    });
  }

  async function runChatTurn(file?: File) {
    setChatGenerating(true);
    setError("");
    try {
      const form = new FormData();
      form.append("chat_prompt", chatPrompt);
      form.append("device", device);
      form.append("voice", voice);
      form.append("mode", "turn");
      Object.entries(params).forEach(([key, value]) => {
        form.append(key, String(value));
      });
      form.append("whisper_language", whisperParams.language);
      form.append("whisper_model", whisperParams.model);
      form.append("whisper_temperature", String(whisperParams.temperature));
      form.append("whisper_prompt", whisperParams.prompt);
      form.append("whisper_task", whisperParams.task);
      if (file) {
        form.append("audio", file);
      } else if (chatText.trim()) {
        form.append("text", chatText.trim());
      }
      const result = await jsonRequest<ChatTurn & { history?: ChatTurn[] }>("/api/lab/turns", {
        method: "POST",
        body: form,
      });
      setChatTranscript(result.transcript || "");
      setChatReply(result.reply || "");
      setLatestChat(result);
      if (result.history) {
        setChatHistory(result.history);
      } else {
        const historyData = await jsonRequest<LabHistory>("/api/lab/history?type=turns");
        setChatHistory(historyData.turns || []);
      }
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Chat turn failed.");
    } finally {
      setChatGenerating(false);
    }
  }

  const runChatMicTurn = React.useCallback((file: File) => runChatTurn(file), [chatPrompt, device, voice, params, whisperParams, chatText]);

  async function playStream(streamUrl: string) {
    const player = new PcmStreamPlayer();
    let sampleRate = 24000;
    setStreamStatus("Connecting...");
    const response = await fetch(streamUrl);
    if (!response.ok || !response.body) {
      throw new Error("Stream request failed.");
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffered = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffered += decoder.decode(value, { stream: true });
      const lines = buffered.split("\n");
      buffered = lines.pop() || "";

      for (const line of lines) {
        if (!line) continue;
        const message = JSON.parse(line);
        if (message.type === "ready") {
          sampleRate = message.sample_rate;
          setStreamStatus("Playing...");
          await player.start();
        } else if (message.type === "chunk") {
          player.enqueue(base64ToFloat32(message.audio), sampleRate);
        } else if (message.type === "done") {
          setStreamStatus("Finishing playback...");
          await player.waitUntilFinished();
          setStreamStatus("Complete.");
          setLatest(message.result);
          const historyData = await jsonRequest<LabHistory>("/api/lab/history?type=generations");
          setHistory(historyData.generations || []);
        } else if (message.type === "error") {
          throw new Error(message.error || "Streaming failed.");
        }
      }
    }
  }

  async function deleteGenerated(item: GeneratedItem) {
    if (!window.confirm(`Delete ${item.filename}?`)) return;
    setError("");
    try {
      const result = await jsonRequest<{ history: GeneratedItem[] }>(`/api/lab/generations/${encodeURIComponent(item.filename)}`, {
        method: "DELETE",
      });
      setHistory(result.history);
      if (latest?.filename === item.filename) {
        setLatest(null);
      }
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Delete failed.");
    }
  }

  return (
    <main>
      <header>
        <div>
          <h1>Voice Lab</h1>
          <p>XTTS cloning, whisper.cpp transcription, and bidirectional voice chat in one workspace.</p>
        </div>
        <div className="status">
          <span>TTS: {status?.cuda_available ? status.cuda_device || "CUDA available" : "CUDA not available"}</span>
          <span>STT: {whisperConfig?.status.gpu_enabled ? `GPU ${whisperConfig.status.device || ""}`.trim() : whisperConfig ? "CPU" : "loading"}</span>
        </div>
      </header>

      {error && <div className="error">{error}</div>}

      <nav className="tabs" aria-label="Voice Lab modes">
        <button className={activeTab === "chat" ? "active" : ""} type="button" onClick={() => setActiveTab("chat")}>
          <Bot size={18} /> Chat
        </button>
        <button className={activeTab === "stt" ? "active" : ""} type="button" onClick={() => setActiveTab("stt")}>
          <Languages size={18} /> STT
        </button>
        <button className={activeTab === "tts" ? "active" : ""} type="button" onClick={() => setActiveTab("tts")}>
          <Play size={18} /> TTS
        </button>
      </nav>

      {activeTab === "chat" && (
        <section className="tab-panel">
          <div className="section-title">
            <h2>
              <Bot size={18} /> Chat
            </h2>
            <button className="icon-button" onClick={() => refresh().catch((caught) => setError(caught.message))} type="button" aria-label="Refresh chat">
              <RefreshCw size={18} />
            </button>
          </div>
          <div className="workspace">
            <div className="editor">
              <label htmlFor="chat-prompt">Assistant prompt</label>
              <textarea
                id="chat-prompt"
                value={chatPrompt}
                onChange={(event) => setChatPrompt(event.target.value)}
                placeholder="Describe the assistant voice and behavior"
              />
              <label htmlFor="chat-text">Manual turn</label>
              <textarea
                id="chat-text"
                value={chatText}
                onChange={(event) => setChatText(event.target.value)}
                placeholder="Type a message or use the microphone button"
              />
            </div>
            <div className="panel">
              <div className="field">
                <label htmlFor="chat-voice">Voice</label>
                <select id="chat-voice" value={voice} onChange={(event) => setVoice(event.target.value)}>
                  {voices.map((option) => (
                    <option key={option.id} value={option.id}>
                      {option.name}
                    </option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label htmlFor="chat-whisper-language">Whisper language</label>
                <input
                  id="chat-whisper-language"
                  value={whisperParams.language}
                  onChange={(event) => setWhisperParams((current) => ({ ...current, language: event.target.value }))}
                />
              </div>
              <NumberField
                label="XTTS Speed"
                value={params.speed}
                min={0.05}
                max={3}
                step={0.01}
                onChange={(value) => setParam("speed", value)}
              />
              <button className="primary" type="button" onClick={() => runChatTurn()} disabled={chatGenerating || !chatText.trim()}>
                {chatGenerating ? <RefreshCw className="spin" size={18} /> : <Mic size={18} />}
                {chatGenerating ? "Working" : "Send text"}
              </button>
              <PushToTalkRecorder
                disabled={chatGenerating}
                onError={setError}
                onRecordingComplete={runChatMicTurn}
              />
            </div>
          </div>
          {latestChat && (
            <section className="result">
              <h2>Latest Turn</h2>
              <div className="meta">
                <Metric label="Transcript" value={latestChat.transcript} />
                <Metric label="Reply" value={latestChat.reply} />
                <Metric label="Backend" value={latestChat.backend} />
                <Metric label="Voice" value={latestChat.xtts.voice || voice} />
              </div>
              <WaveAudioPlayer src={latestChat.xtts.audio_url} />
            </section>
          )}
          <section className="history">
            <h2>Chat History</h2>
            {chatHistory.length === 0 ? (
              <p className="muted">No turns yet.</p>
            ) : (
              <ul>
                {chatHistory.map((item) => (
                  <li key={item.xtts.filename}>
                    <span>
                      <strong>{item.transcript}</strong>
                      <span className="muted">{item.reply}</span>
                    </span>
                    <a className="icon-button" href={item.xtts.audio_url} aria-label="Open chat audio">
                      <Download size={18} />
                    </a>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </section>
      )}

      {activeTab === "stt" && (
        <section className="tab-panel">
          <div className="section-title">
            <h2>
              <Languages size={18} /> STT
            </h2>
            <button className="icon-button" onClick={() => refresh().catch((caught) => setError(caught.message))} type="button" aria-label="Refresh STT">
              <RefreshCw size={18} />
            </button>
          </div>
          <section className="stt-controls" aria-label="STT model and response metrics">
            <div className="field">
              <label htmlFor="whisper-model">STT Model</label>
              <select
                id="whisper-model"
                value={whisperParams.model}
                onChange={(event) => setWhisperParams((current) => ({ ...current, model: event.target.value }))}
              >
                {whisperModels.map((option) => (
                  <option key={option.id} value={option.id}>
                    {option.name}
                  </option>
                ))}
              </select>
            </div>
            <div className="response-meter">
              <Timer size={18} />
              <div>
                <span>Front-end response</span>
                <strong>{whisperTranscribing ? "Measuring..." : whisperResponseSeconds === null ? "No run yet" : formatSeconds(whisperResponseSeconds)}</strong>
              </div>
            </div>
            <div className="response-meter">
              <Languages size={18} />
              <div>
                <span>Active model</span>
                <strong>{formatModelName(whisperModels, whisperParams.model)}</strong>
              </div>
            </div>
          </section>
          <div className="workspace">
            <div className="editor">
              <PushToTalkRecorder
                disabled={whisperTranscribing}
                onError={setError}
                onRecordingComplete={transcribeMicRecording}
              />
              <div className="secondary-upload">
                <label htmlFor="whisper-file">Audio file</label>
                <input
                  id="whisper-file"
                  type="file"
                  accept=".wav,.mp3,.flac,audio/wav,audio/mpeg,audio/flac,audio/webm,audio/ogg"
                  onChange={(event) => {
                    const file = event.target.files?.[0];
                    if (file) {
                      previewUploadedWhisperFile(file);
                      transcribeWhisper(file).catch((caught) => setError(caught instanceof Error ? caught.message : "Transcription failed."));
                    }
                    event.target.value = "";
                  }}
                />
              </div>
              <div className="muted small">
                {whisperTranscribing ? "Transcribing..." : whisperFileName || "Hold to talk or upload a clip."}
              </div>
              {(whisperPreviewBlob || whisperUploadUrl) && <WaveAudioPlayer blob={whisperPreviewBlob} src={whisperUploadUrl || undefined} />}
            </div>
            <div className="panel">
              <label htmlFor="whisper-prompt">Prompt</label>
              <textarea
                id="whisper-prompt"
                value={whisperParams.prompt}
                onChange={(event) => setWhisperParams((current) => ({ ...current, prompt: event.target.value }))}
                placeholder="Context or expected vocabulary"
              />
              <div className="field">
                <label htmlFor="whisper-language">Language</label>
                <input
                  id="whisper-language"
                  value={whisperParams.language}
                  onChange={(event) => setWhisperParams((current) => ({ ...current, language: event.target.value }))}
                />
              </div>
              <NumberField
                label="Temperature"
                value={whisperParams.temperature}
                min={0}
                max={2}
                step={0.01}
                onChange={(value) => setWhisperParams((current) => ({ ...current, temperature: value }))}
              />
              <div className="field">
                <label htmlFor="whisper-task">Task</label>
                <select
                  id="whisper-task"
                  value={whisperParams.task}
                  onChange={(event) => setWhisperParams((current) => ({ ...current, task: event.target.value as WhisperParams["task"] }))}
                >
                  <option value="transcribe">Transcribe</option>
                  <option value="translate">Translate</option>
                </select>
              </div>
              <div className="muted small">
                {whisperConfig ? `${whisperConfig.status.label} · ${whisperConfig.status.reachable ? "ready" : "offline"}` : "Awaiting whisper config"}
              </div>
            </div>
          </div>
          {latestWhisper && (
            <section className="result">
              <h2>Latest Transcript</h2>
              <p>{latestWhisper.text}</p>
              <div className="meta">
                <Metric label="Response" value={formatSeconds(latestWhisper.response_wall_seconds)} />
                <Metric label="Model" value={formatModelName(whisperModels, latestWhisper.model)} />
                <Metric label="Task" value={latestWhisper.params.task} />
                <Metric label="Source" value={latestWhisper.source_name || latestWhisper.filename} />
              </div>
            </section>
          )}
          <section className="history">
            <h2>STT History</h2>
            {whisperHistory.length === 0 ? (
              <p className="muted">No transcriptions yet.</p>
            ) : (
              <ul>
                {whisperHistory.map((item) => (
                  <li key={item.filename}>
                    <span>
                      <strong>{item.filename}</strong>
                      <span className="muted">
                        {formatModelName(whisperModels, item.model)} · {item.text}
                      </span>
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </section>
      )}

      {activeTab === "tts" && (
        <section className="tab-panel">
          <div className="section-title">
            <h2>
              <Play size={18} /> TTS
            </h2>
            <button className="icon-button" onClick={() => refresh().catch((caught) => setError(caught.message))} type="button" aria-label="Refresh TTS">
              <RefreshCw size={18} />
            </button>
          </div>
          <section className="workspace">
            <div className="editor">
              <label htmlFor="text">Text</label>
              <textarea id="text" value={text} onChange={(event) => setText(event.target.value)} />
            </div>

            <div className="panel">
              <div className="field">
                <label htmlFor="voice">Voice</label>
                <select id="voice" value={voice} onChange={(event) => setVoice(event.target.value)}>
                  {voices.map((option) => (
                    <option key={option.id} value={option.id}>
                      {option.name}
                    </option>
                  ))}
                </select>
              </div>

              <label className="upload">
                <Upload size={18} />
                <span>{uploading ? "Uploading..." : "Upload Voice"}</span>
                <input type="file" accept=".wav,.mp3,.flac,audio/wav,audio/mpeg,audio/flac" onChange={uploadVoice} disabled={uploading} />
              </label>

              <div className="segmented">
                <button className={device === "gpu" ? "active" : ""} onClick={() => setDevice("gpu")} type="button">
                  GPU
                </button>
                <button className={device === "cpu" ? "active" : ""} onClick={() => setDevice("cpu")} type="button">
                  CPU
                </button>
              </div>

              <div className="segmented">
                <button className={mode === "file" ? "active" : ""} onClick={() => setMode("file")} type="button">
                  <Play size={16} /> File
                </button>
                <button className={mode === "stream" ? "active" : ""} onClick={() => setMode("stream")} type="button">
                  <Radio size={16} /> Stream
                </button>
              </div>
            </div>
          </section>

          <section className="params">
            <NumberField label="Temperature" value={params.temperature} min={0.01} max={2} step={0.01} onChange={(value) => setParam("temperature", value)} />
            <NumberField label="Top P" value={params.top_p} min={0} max={1} step={0.01} onChange={(value) => setParam("top_p", value)} />
            <NumberField label="Top K" value={params.top_k} min={0} max={500} step={1} onChange={(value) => setParam("top_k", value)} />
            <NumberField label="Speed" value={params.speed} min={0.05} max={3} step={0.01} onChange={(value) => setParam("speed", value)} />
            <NumberField label="Length Penalty" value={params.length_penalty} min={0} max={10} step={0.01} onChange={(value) => setParam("length_penalty", value)} />
            <NumberField label="Repetition Penalty" value={params.repetition_penalty} min={0} max={50} step={0.01} onChange={(value) => setParam("repetition_penalty", value)} />
            <NumberField label="Beams" value={params.num_beams} min={1} max={10} step={1} onChange={(value) => setParam("num_beams", value)} />
            <NumberField label="Stream Chunk" value={params.stream_chunk_size} min={1} max={200} step={1} onChange={(value) => setParam("stream_chunk_size", value)} />
            <NumberField label="Overlap Samples" value={params.overlap_wav_len} min={0} max={8192} step={1} onChange={(value) => setParam("overlap_wav_len", value)} />
            <label className="checkbox">
              <input type="checkbox" checked={params.do_sample} onChange={(event) => setParam("do_sample", event.target.checked)} />
              Sample mode
            </label>
            <label className="checkbox">
              <input type="checkbox" checked={params.split_text} onChange={(event) => setParam("split_text", event.target.checked)} />
              Split text
            </label>
            <div className="field wide">
              <label htmlFor="hf">HF Generate Kwargs JSON</label>
              <input id="hf" value={params.hf_generate_kwargs} onChange={(event) => setParam("hf_generate_kwargs", event.target.value)} />
            </div>
          </section>

          <div className="actions">
            <button className="primary" onClick={generate} disabled={generating || !voice || !text.trim()} type="button">
              {generating ? <RefreshCw className="spin" size={18} /> : mode === "stream" ? <Radio size={18} /> : <Play size={18} />}
              {generating ? "Generating" : mode === "stream" ? "Stream" : "Generate File"}
            </button>
            {streamStatus && <span className="muted">{streamStatus}</span>}
          </div>

          {latest && (
            <section className="result">
              <h2>Latest Audio</h2>
              <WaveAudioPlayer src={latest.audio_url} />
              <div className="meta">
                <Metric label="Audio" value={formatSeconds(latest.generated_seconds)} />
                <Metric label="Inference" value={formatSeconds(latest.inference_wall_seconds)} />
                <Metric label="Device" value={latest.device} />
                <Metric label="Voice" value={latest.voice || voice} />
              </div>
            </section>
          )}

          <section className="history">
            <div className="section-title">
              <h2>Generated Files</h2>
              <button className="icon-button" onClick={() => refresh().catch((caught) => setError(caught.message))} type="button" aria-label="Refresh generated files">
                <RefreshCw size={18} />
              </button>
            </div>
            {history.length === 0 ? (
              <p className="muted">No files generated yet.</p>
            ) : (
              <ul>
                {history.map((item) => (
                  <li key={item.filename}>
                    <div className="file-info">
                      <strong>{item.filename}</strong>
                      <span>{item.device} · {formatSeconds(item.generated_seconds)} audio · {formatSeconds(item.inference_wall_seconds)} inference</span>
                      <WaveAudioPlayer src={item.audio_url} compact />
                    </div>
                    <div className="row-actions">
                      <a className="icon-button" href={item.audio_url} aria-label={`Open ${item.filename}`}>
                        <Download size={18} />
                      </a>
                      <button className="icon-button danger" onClick={() => deleteGenerated(item)} type="button" aria-label={`Delete ${item.filename}`}>
                        <Trash2 size={18} />
                      </button>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </section>
      )}
    </main>
  );
}

function NumberField(props: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
}) {
  return (
    <div className="field">
      <label>{props.label}</label>
      <input
        type="number"
        min={props.min}
        max={props.max}
        step={props.step}
        value={props.value}
        onChange={(event) => props.onChange(numberValue(event.target.value, props.value))}
      />
    </div>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
