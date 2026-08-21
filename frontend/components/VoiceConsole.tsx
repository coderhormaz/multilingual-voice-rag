"use client";

import { AnimatePresence, motion } from "framer-motion";
import { FormEvent, useCallback, useEffect, useRef, useState } from "react";

import { useSarvamRecorder } from "@/hooks/useSarvamRecorder";
import { getReadiness, streamRag } from "@/lib/api";
import type { PipelineStage, RagResult, Readiness } from "@/lib/types";
import { PipelineRail } from "./PipelineRail";
import { ResultView } from "./ResultView";
import { Waveform } from "./Waveform";

export function VoiceConsole() {
  const [query, setQuery] = useState("");
  const [stage, setStage] = useState<PipelineStage>("ready");
  const [result, setResult] = useState<RagResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [readiness, setReadiness] = useState<Readiness | null>(null);
  const [backendStatus, setBackendStatus] = useState<"checking" | "online" | "offline">("checking");
  const abortRef = useRef<AbortController | null>(null);

  const runQuery = useCallback(async (value: string, sttFinalizeMs?: number) => {
    const clean = value.trim();
    if (clean.length < 2) {
      setError("Say or type a complete question first.");
      return;
    }
    abortRef.current?.abort();
    abortRef.current = new AbortController();
    setError(null);
    setResult(null);
    setStage("retrieving");
    try {
      const response = await streamRag(clean, {
        signal: abortRef.current.signal,
        onStage: setStage,
        sttFinalizeMs,
      });
      setResult(response);
      setStage("complete");
    } catch (reason) {
      if ((reason as Error).name === "AbortError") return;
      setError(reason instanceof Error ? reason.message : "The pipeline failed safely.");
      setStage("ready");
    }
  }, []);

  const onVoiceFinal = useCallback((value: string, sttFinalizeMs?: number) => {
    setQuery(value);
    void runQuery(value, sttFinalizeMs);
  }, [runQuery]);
  const onTranscript = useCallback((value: string) => setQuery(value), []);
  const recorder = useSarvamRecorder({ onFinal: onVoiceFinal, onTranscript });

  const refreshReadiness = useCallback(async (signal?: AbortSignal) => {
    try {
      const next = await getReadiness(signal);
      setReadiness(next);
      setBackendStatus("online");
    } catch (reason) {
      if ((reason as Error).name === "AbortError") return;
      setReadiness(null);
      setBackendStatus("offline");
    }
  }, []);

  const retryReadiness = useCallback(() => {
    setBackendStatus("checking");
    void refreshReadiness();
  }, [refreshReadiness]);

  useEffect(() => {
    const controller = new AbortController();
    getReadiness(controller.signal)
      .then((next) => {
        setReadiness(next);
        setBackendStatus("online");
      })
      .catch((reason: unknown) => {
        if ((reason as Error).name === "AbortError") return;
        setReadiness(null);
        setBackendStatus("offline");
      });
    return () => {
      controller.abort();
      abortRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    if (!result) return;
    const frame = window.requestAnimationFrame(() => {
      document.getElementById("result")?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
    return () => window.cancelAnimationFrame(frame);
  }, [result]);

  const submit = (event: FormEvent) => {
    event.preventDefault();
    void runQuery(query);
  };

  const toggleMic = () => {
    if (recorder.state === "listening" || recorder.state === "connecting") void recorder.stop();
    else void recorder.start();
  };

  const reset = () => {
    abortRef.current?.abort();
    recorder.reset();
    setQuery("");
    setError(null);
    setResult(null);
    setStage("ready");
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const activeError = error ?? recorder.error;
  const micActive = recorder.state === "listening" || recorder.state === "connecting";
  const pipelineAvailable = backendStatus === "online" && readiness?.status === "ready";
  const micAvailable = pipelineAvailable && readiness?.stt === "configured";
  const visibleStage: PipelineStage = recorder.state === "listening"
    ? "listening"
    : recorder.state === "finalizing"
      ? "transcribing"
      : stage;
  const micLabel = micActive
    ? "LISTENING"
    : backendStatus === "checking"
      ? "VOICE CHECK"
      : backendStatus === "offline"
        ? "BACKEND OFFLINE"
        : micAvailable
          ? "TAP TO SPEAK"
          : "VOICE LOCKED";
  const micStatus = micActive
    ? visibleStage.toUpperCase()
    : backendStatus === "offline"
      ? "RUN API"
      : backendStatus === "online" && !pipelineAvailable
        ? "PIPELINE UNAVAILABLE"
        : visibleStage.toUpperCase();
  return (
    <>
      <main className="voice-console">
        <section className="hero-grid">
          <div className="hero-copy">
            <p className="task-label">HH GOA 2026 / TASK 02</p>
            <h1><span>LESS NOISE.</span><span>MORE SIGNAL.</span></h1>
            <p className="subtitle">Ask the dataset anything. Out loud.</p>
            <span className="hashtag">#RAGInGoa</span>
          </div>
          <div className="mic-zone">
            <div className="signal-rings" aria-hidden="true">
              {Array.from({ length: 5 }, (_, index) => <i key={index} />)}
            </div>
            <Waveform active={micActive} />
            <motion.button
              className={`mic-button ${micActive ? "active" : ""}`}
              type="button"
              onClick={toggleMic}
              disabled={!micAvailable && !micActive}
              whileTap={{ scale: 0.97 }}
              aria-label={micActive ? "Stop recording" : "Start recording"}
            >
              <svg viewBox="0 0 64 64" aria-hidden="true">
                <rect x="23" y="7" width="18" height="33" rx="9" />
                <path d="M16 31c0 10 6 16 16 16s16-6 16-16M32 47v10M23 57h18" />
              </svg>
              <strong>{micLabel}</strong>
              <span>{micStatus}</span>
            </motion.button>
          </div>
        </section>
        <form className="transcript-form" onSubmit={submit}>
          <label htmlFor="transcript">TRANSCRIPT / EDITABLE</label>
          <div>
            <textarea
              id="transcript"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Your live transcript appears here. You can also type a question."
              rows={2}
            />
            <button type="submit" disabled={!pipelineAvailable || !["ready", "complete"].includes(visibleStage) || query.trim().length < 2}>
              FIND SIGNAL <span>→</span>
            </button>
          </div>
          <AnimatePresence>
            {activeError && (
              <motion.p className="inline-error" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} role="alert">
                {activeError}
              </motion.p>
            )}
          </AnimatePresence>
        </form>
        <PipelineRail current={visibleStage} />
        <div className={`system-note ${readiness?.status === "unavailable" || backendStatus === "offline" ? "degraded" : ""}`}>
          <span>SYSTEM / {backendStatus === "offline" ? "OFFLINE" : readiness?.status?.toUpperCase() ?? "CHECKING"}</span>
          <p>
            {backendStatus === "offline"
              ? "FastAPI is not reachable on port 8000. Start the full stack with npm run dev."
              : readiness
              ? readiness.status === "ready"
                ? `${readiness.retrieval.replaceAll("_", " ").toUpperCase()} · ${readiness.embeddings.replaceAll("_", " ").toUpperCase()} · STT ${readiness.stt.replaceAll("_", " ").toUpperCase()}`
                : readiness.details.join(" ")
              : "Waiting for the backend readiness signal."}
          </p>
          {backendStatus === "offline" && (
            <button type="button" onClick={retryReadiness}>RETRY CONNECTION</button>
          )}
        </div>
      </main>
      {result && <ResultView result={result} onReset={reset} />}
    </>
  );
}
