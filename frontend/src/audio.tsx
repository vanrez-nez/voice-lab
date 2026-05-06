import React from "react";
import { Mic, Pause, Play } from "lucide-react";
import WaveSurfer from "wavesurfer.js";
import RecordPlugin from "wavesurfer.js/dist/plugins/record.esm.js";
import SpectrogramPlugin from "wavesurfer.js/dist/plugins/spectrogram.esm.js";

export class PcmStreamPlayer {
  private audioContext: AudioContext | null = null;
  private nextStartTime = 0;
  private started = false;
  private pending: Array<{ samples: Float32Array<ArrayBufferLike>; sampleRate: number }> = [];

  async start() {
    if (!this.audioContext) {
      this.audioContext = new AudioContext();
    }
    if (this.audioContext.state === "suspended") {
      await this.audioContext.resume();
    }
    this.nextStartTime = Math.max(this.nextStartTime, this.audioContext.currentTime + 0.12);
    this.started = true;
    const pending = this.pending;
    this.pending = [];
    pending.forEach(({ samples, sampleRate }) => this.enqueue(samples, sampleRate));
  }

  enqueue(samples: Float32Array<ArrayBufferLike>, sampleRate: number) {
    if (!this.started || !this.audioContext) {
      this.pending.push({ samples, sampleRate });
      return;
    }
    const buffer = this.audioContext.createBuffer(1, samples.length, sampleRate);
    buffer.copyToChannel(new Float32Array(samples), 0);
    const source = this.audioContext.createBufferSource();
    source.buffer = buffer;
    source.connect(this.audioContext.destination);
    const currentTime = this.audioContext.currentTime;
    this.nextStartTime = Math.max(this.nextStartTime, currentTime + 0.04);
    source.start(this.nextStartTime);
    this.nextStartTime += buffer.duration;
  }

  async waitUntilFinished() {
    if (!this.audioContext) return;
    const remainingMs = Math.max(0, (this.nextStartTime - this.audioContext.currentTime) * 1000);
    await new Promise((resolve) => window.setTimeout(resolve, remainingMs + 150));
  }
}

export function base64ToFloat32(base64: string) {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return new Float32Array(bytes.buffer);
}

export type PushToTalkHandle = {
  start: () => Promise<void>;
  stop: () => void;
  isRecording: () => boolean;
};

type PushToTalkRecorderProps = {
  disabled?: boolean;
  minDurationMs?: number;
  onError: (message: string) => void;
  onRecordingComplete: (file: File) => void | Promise<void>;
};

function isEditableTarget(target: EventTarget | null) {
  if (!(target instanceof HTMLElement)) return false;
  const tagName = target.tagName.toLowerCase();
  return tagName === "input" || tagName === "textarea" || tagName === "select" || target.isContentEditable;
}

function preferredMicMimeType() {
  if (typeof MediaRecorder === "undefined") return undefined;
  return ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/wav"].find((type) => MediaRecorder.isTypeSupported(type));
}

function audioExtension(type: string) {
  if (type.includes("wav")) return "wav";
  if (type.includes("mpeg") || type.includes("mp3")) return "mp3";
  if (type.includes("mp4")) return "m4a";
  if (type.includes("ogg")) return "ogg";
  return "webm";
}

export const PushToTalkRecorder = React.forwardRef<PushToTalkHandle, PushToTalkRecorderProps>(function PushToTalkRecorder(
  { disabled = false, minDurationMs = 300, onError, onRecordingComplete },
  ref,
) {
  const waveRef = React.useRef<HTMLDivElement | null>(null);
  const spectrogramRef = React.useRef<HTMLDivElement | null>(null);
  const wavesurferRef = React.useRef<WaveSurfer | null>(null);
  const recorderRef = React.useRef<RecordPlugin | null>(null);
  const durationRef = React.useRef(0);
  const recordingRef = React.useRef(false);
  const [recording, setRecording] = React.useState(false);
  const [durationMs, setDurationMs] = React.useState(0);

  React.useEffect(() => {
    if (!waveRef.current || !spectrogramRef.current) return;
    const recorder = RecordPlugin.create({
      scrollingWaveform: true,
      scrollingWaveformWindow: 6,
      renderRecordedAudio: true,
      mediaRecorderTimeslice: 250,
      mimeType: preferredMicMimeType(),
    });
    const wavesurfer = WaveSurfer.create({
      container: waveRef.current,
      height: 76,
      waveColor: "#9fb3bd",
      progressColor: "#146c5f",
      cursorColor: "#2f4858",
      cursorWidth: 1,
      barWidth: 2,
      barGap: 1,
      barRadius: 2,
      normalize: true,
      plugins: [
        recorder,
        SpectrogramPlugin.create({
          container: spectrogramRef.current,
          height: 88,
          fftSamples: 512,
          labels: false,
          colorMap: "roseus",
        }),
      ],
    });
    recorderRef.current = recorder;
    wavesurferRef.current = wavesurfer;

    const unsubStart = recorder.on("record-start", () => {
      durationRef.current = 0;
      recordingRef.current = true;
      setDurationMs(0);
      setRecording(true);
    });
    const unsubProgress = recorder.on("record-progress", (duration) => {
      durationRef.current = duration;
      setDurationMs(duration);
    });
    const unsubEnd = recorder.on("record-end", (blob) => {
      const duration = durationRef.current;
      recordingRef.current = false;
      setRecording(false);
      if (duration < minDurationMs) {
        onError("Hold a little longer before releasing.");
        return;
      }
      const type = blob.type || "audio/webm";
      const file = new File([blob], `browser-mic.${audioExtension(type)}`, { type });
      void onRecordingComplete(file);
    });

    return () => {
      unsubStart();
      unsubProgress();
      unsubEnd();
      wavesurfer.destroy();
      wavesurferRef.current = null;
      recorderRef.current = null;
    };
  }, [minDurationMs, onError, onRecordingComplete]);

  const start = React.useCallback(async () => {
    if (disabled || recordingRef.current) return;
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      onError("This browser does not support microphone capture.");
      return;
    }
    try {
      onError("");
      await recorderRef.current?.startRecording();
    } catch (caught) {
      recordingRef.current = false;
      setRecording(false);
      onError(caught instanceof Error ? caught.message : "Microphone capture failed.");
    }
  }, [disabled, onError]);

  const stop = React.useCallback(() => {
    if (!recordingRef.current) return;
    recorderRef.current?.stopRecording();
  }, []);

  React.useImperativeHandle(ref, () => ({
    start,
    stop,
    isRecording: () => recordingRef.current,
  }));

  React.useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.code !== "Space" || event.repeat || isEditableTarget(event.target)) return;
      event.preventDefault();
      void start();
    };
    const onKeyUp = (event: KeyboardEvent) => {
      if (event.code !== "Space" || isEditableTarget(event.target)) return;
      event.preventDefault();
      stop();
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [start, stop]);

  return (
    <div className="audio-recorder">
      <button
        className={`push-to-talk ${recording ? "recording" : ""}`}
        type="button"
        disabled={disabled}
        onPointerDown={(event) => {
          event.currentTarget.setPointerCapture(event.pointerId);
          void start();
        }}
        onPointerUp={stop}
        onPointerCancel={stop}
        onPointerLeave={stop}
      >
        <Mic size={22} />
        <span>{recording ? "Release to transcribe" : "Hold to talk"}</span>
      </button>
      <div className="recording-status">{recording ? `${(durationMs / 1000).toFixed(1)} s` : "Mic ready"}</div>
      <div className="waveform" ref={waveRef} />
      <div className="spectrogram" ref={spectrogramRef} />
    </div>
  );
});

type WaveAudioPlayerProps = {
  src?: string;
  blob?: Blob | null;
  compact?: boolean;
};

export function WaveAudioPlayer({ src, blob = null, compact = false }: WaveAudioPlayerProps) {
  const waveRef = React.useRef<HTMLDivElement | null>(null);
  const spectrogramRef = React.useRef<HTMLDivElement | null>(null);
  const wavesurferRef = React.useRef<WaveSurfer | null>(null);
  const [playing, setPlaying] = React.useState(false);
  const [ready, setReady] = React.useState(false);
  const [error, setError] = React.useState("");

  React.useEffect(() => {
    if (!waveRef.current || !spectrogramRef.current || (!src && !blob)) return;
    setReady(false);
    setPlaying(false);
    setError("");
    const wavesurfer = WaveSurfer.create({
      container: waveRef.current,
      height: compact ? 48 : 72,
      waveColor: "#9fb3bd",
      progressColor: "#146c5f",
      cursorColor: "#2f4858",
      cursorWidth: 1,
      barWidth: compact ? 2 : 3,
      barGap: 1,
      barRadius: 2,
      normalize: true,
      plugins: [
        SpectrogramPlugin.create({
          container: spectrogramRef.current,
          height: compact ? 56 : 78,
          fftSamples: 512,
          labels: false,
          colorMap: "roseus",
        }),
      ],
    });
    wavesurferRef.current = wavesurfer;
    const unsubReady = wavesurfer.on("ready", () => setReady(true));
    const unsubPlay = wavesurfer.on("play", () => setPlaying(true));
    const unsubPause = wavesurfer.on("pause", () => setPlaying(false));
    const unsubFinish = wavesurfer.on("finish", () => setPlaying(false));
    const unsubError = wavesurfer.on("error", (caught) => setError(caught.message || "Audio could not be decoded."));

    if (blob) {
      wavesurfer.loadBlob(blob).catch((caught) => setError(caught instanceof Error ? caught.message : "Audio could not be loaded."));
    } else if (src) {
      wavesurfer.load(src).catch((caught) => setError(caught instanceof Error ? caught.message : "Audio could not be loaded."));
    }

    return () => {
      unsubReady();
      unsubPlay();
      unsubPause();
      unsubFinish();
      unsubError();
      wavesurfer.destroy();
      wavesurferRef.current = null;
    };
  }, [blob, compact, src]);

  if (!src && !blob) {
    return null;
  }

  return (
    <div className={`audio-player ${compact ? "compact" : ""}`}>
      <button className="icon-button" type="button" disabled={!ready} onClick={() => void wavesurferRef.current?.playPause()} aria-label={playing ? "Pause" : "Play"}>
        {playing ? <Pause size={18} /> : <Play size={18} />}
      </button>
      <div className="audio-visuals">
        <div className="waveform" ref={waveRef} />
        <div className="spectrogram" ref={spectrogramRef} />
        {error && <div className="muted small">{error}</div>}
      </div>
    </div>
  );
}
