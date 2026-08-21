"use client";

import { useCallback, useEffect, useRef, useState } from "react";

type RecorderState = "idle" | "connecting" | "listening" | "finalizing" | "error";

interface UseSarvamRecorderOptions {
  onFinal: (transcript: string, sttFinalizeMs?: number) => void;
  onTranscript?: (transcript: string) => void;
}

function arrayBufferToBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  let binary = "";
  for (let index = 0; index < bytes.byteLength; index += 1) {
    binary += String.fromCharCode(bytes[index]);
  }
  return btoa(binary);
}

export function useSarvamRecorder({ onFinal, onTranscript }: UseSarvamRecorderOptions) {
  const [state, setState] = useState<RecorderState>("idle");
  const [transcript, setTranscript] = useState("");
  const [error, setError] = useState<string | null>(null);
  const socketRef = useRef<WebSocket | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const contextRef = useRef<AudioContext | null>(null);
  const sourceRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const workletRef = useRef<AudioWorkletNode | null>(null);
  const finalizeTimerRef = useRef<number | null>(null);
  const sessionRef = useRef(0);
  const stateRef = useRef<RecorderState>("idle");
  const transcriptRef = useRef("");
  const finalCallbackRef = useRef(onFinal);
  const transcriptCallbackRef = useRef(onTranscript);
  const speechSeenRef = useRef(false);
  const deliveredRef = useRef(false);
  const lastVoiceAtRef = useRef<number | null>(null);
  const finalizeRef = useRef<() => Promise<void>>(async () => undefined);

  useEffect(() => {
    finalCallbackRef.current = onFinal;
    transcriptCallbackRef.current = onTranscript;
  }, [onFinal, onTranscript]);

  const transition = useCallback((next: RecorderState) => {
    stateRef.current = next;
    setState(next);
  }, []);

  const releaseAudio = useCallback(async () => {
    workletRef.current?.disconnect();
    sourceRef.current?.disconnect();
    streamRef.current?.getTracks().forEach((track) => track.stop());
    if (contextRef.current && contextRef.current.state !== "closed") {
      await contextRef.current.close();
    }
    workletRef.current = null;
    sourceRef.current = null;
    streamRef.current = null;
    contextRef.current = null;
  }, []);

  const closeSocket = useCallback(() => {
    const socket = socketRef.current;
    if (socket) {
      socket.onopen = null;
      socket.onerror = null;
      socket.onmessage = null;
      socket.onclose = null;
      if (socket.readyState === WebSocket.CONNECTING || socket.readyState === WebSocket.OPEN) {
        socket.close(1000, "complete");
      }
    }
    socketRef.current = null;
  }, []);

  const clearFinalizeTimer = useCallback(() => {
    if (finalizeTimerRef.current !== null) {
      window.clearTimeout(finalizeTimerRef.current);
      finalizeTimerRef.current = null;
    }
  }, []);

  const stop = useCallback(async () => {
    if (!['listening', 'connecting'].includes(stateRef.current)) return;
    transition("finalizing");
    await releaseAudio();
    if (socketRef.current?.readyState === WebSocket.OPEN) {
      socketRef.current.send(JSON.stringify({ type: "flush" }));
      clearFinalizeTimer();
      finalizeTimerRef.current = window.setTimeout(() => {
        finalizeTimerRef.current = null;
        if (stateRef.current === "finalizing") {
          closeSocket();
          transition("idle");
          if (transcriptRef.current.trim() && !deliveredRef.current) {
            deliveredRef.current = true;
            const sttMs = lastVoiceAtRef.current === null
              ? undefined
              : performance.now() - lastVoiceAtRef.current;
            finalCallbackRef.current(transcriptRef.current.trim(), sttMs);
          }
          else setError("No speech was detected. Try again or type your question.");
        }
      }, 1800);
    } else {
      transition("idle");
    }
  }, [clearFinalizeTimer, closeSocket, releaseAudio, transition]);

  useEffect(() => {
    finalizeRef.current = stop;
  }, [stop]);

  const start = useCallback(async () => {
    if (!["idle", "error"].includes(stateRef.current)) return;
    const session = sessionRef.current + 1;
    sessionRef.current = session;
    transition("connecting");
    clearFinalizeTimer();
    closeSocket();
    await releaseAudio();
    setError(null);
    setTranscript("");
    transcriptRef.current = "";
    speechSeenRef.current = false;
    deliveredRef.current = false;
    lastVoiceAtRef.current = null;
    if (!navigator.mediaDevices?.getUserMedia) {
      setError("Microphone capture requires HTTPS or localhost in a supported browser.");
      transition("error");
      return;
    }

    try {
      const wsBase = process.env.NEXT_PUBLIC_API_WS_URL ?? "ws://localhost:8000";
      const socket = new WebSocket(`${wsBase.replace(/\/$/, "")}/ws/stt?language=unknown`);
      socketRef.current = socket;

      await new Promise<void>((resolve, reject) => {
        const timeout = window.setTimeout(() => {
          reject(new Error("STT connection timed out. Is the FastAPI service running?"));
        }, 6000);
        socket.onopen = () => {
          window.clearTimeout(timeout);
          resolve();
        };
        socket.onerror = () => {
          window.clearTimeout(timeout);
          reject(new Error("Could not connect to live transcription."));
        };
      });

      if (sessionRef.current !== session || socketRef.current !== socket) return;

      socket.onmessage = (event) => {
        let message: Record<string, unknown>;
        try {
          message = JSON.parse(String(event.data)) as Record<string, unknown>;
        } catch {
          setError("The transcription service returned an invalid response.");
          transition("error");
          sessionRef.current += 1;
          closeSocket();
          void releaseAudio();
          return;
        }
        if (message.type === "error") {
          setError(String(message.message ?? "Live transcription is unavailable."));
          transition("error");
          sessionRef.current += 1;
          closeSocket();
          void releaseAudio();
          return;
        }
        if (message.type === "speech_event") {
          if (message.event === "start") speechSeenRef.current = true;
          if (
            message.event === "end"
            && speechSeenRef.current
            && stateRef.current === "listening"
          ) {
            void finalizeRef.current();
          }
          return;
        }
        if (message.type === "transcript") {
          const value = String(message.transcript ?? "").trim();
          if (value) {
            transcriptRef.current = value;
            setTranscript(value);
            transcriptCallbackRef.current?.(value);
          }
          if (message.final === true && value && !deliveredRef.current) {
            deliveredRef.current = true;
            clearFinalizeTimer();
            closeSocket();
            transition("idle");
            void releaseAudio();
            const sttMs = lastVoiceAtRef.current === null
              ? undefined
              : performance.now() - lastVoiceAtRef.current;
            finalCallbackRef.current(value, sttMs);
          }
        }
      };
      socket.onclose = () => {
        if (stateRef.current === "listening" || stateRef.current === "connecting") {
          setError("Live transcription disconnected. Your transcript remains editable.");
          transition("error");
          sessionRef.current += 1;
          void releaseAudio();
        }
      };

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      if (sessionRef.current !== session || socketRef.current !== socket) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      streamRef.current = stream;
      const context = new AudioContext({ latencyHint: "interactive" });
      contextRef.current = context;
      await context.audioWorklet.addModule("/pcm-worklet.js");
      if (sessionRef.current !== session || socketRef.current !== socket) {
        await releaseAudio();
        return;
      }
      const source = context.createMediaStreamSource(stream);
      const worklet = new AudioWorkletNode(context, "signal-pcm-processor");
      const silent = context.createGain();
      silent.gain.value = 0;
      worklet.port.onmessage = ({
        data,
      }: MessageEvent<{ pcm: ArrayBuffer; rms: number }>) => {
        if (data.rms >= 0.012) lastVoiceAtRef.current = performance.now();
        if (socket.readyState === WebSocket.OPEN) {
          socket.send(JSON.stringify({ type: "audio", data: arrayBufferToBase64(data.pcm) }));
        }
      };
      source.connect(worklet);
      worklet.connect(silent);
      silent.connect(context.destination);
      sourceRef.current = source;
      workletRef.current = worklet;
      transition("listening");
    } catch (reason) {
      if (sessionRef.current !== session) return;
      await releaseAudio();
      closeSocket();
      const message = reason instanceof Error ? reason.message : "Microphone access failed.";
      setError(message);
      transition("error");
    }
  }, [clearFinalizeTimer, closeSocket, releaseAudio, transition]);

  const reset = useCallback(() => {
    sessionRef.current += 1;
    clearFinalizeTimer();
    closeSocket();
    void releaseAudio();
    setTranscript("");
    transcriptRef.current = "";
    speechSeenRef.current = false;
    deliveredRef.current = false;
    lastVoiceAtRef.current = null;
    setError(null);
    transition("idle");
  }, [clearFinalizeTimer, closeSocket, releaseAudio, transition]);

  useEffect(
    () => () => {
      sessionRef.current += 1;
      clearFinalizeTimer();
      closeSocket();
      void releaseAudio();
    },
    [clearFinalizeTimer, closeSocket, releaseAudio],
  );

  return { state, transcript, error, start, stop, reset };
}
