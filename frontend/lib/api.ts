import type {
  BenchmarkData,
  ChunkStrategy,
  LabResult,
  PipelineStage,
  RagResult,
  Readiness,
  VoiceBenchmarkData,
} from "./types";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

async function checked<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const payload = await response.json().catch(() => ({ detail: "Request failed" }));
    throw new Error(payload.detail ?? "Request failed");
  }
  return response.json() as Promise<T>;
}

export async function getReadiness(signal?: AbortSignal): Promise<Readiness> {
  const response = await fetch(`${API_URL}/readyz`, { cache: "no-store", signal });
  if (response.status === 503) return response.json() as Promise<Readiness>;
  return checked<Readiness>(response);
}

export async function getBenchmarks(): Promise<BenchmarkData> {
  return checked<BenchmarkData>(
    await fetch(`${API_URL}/api/v1/benchmarks/latest`, { cache: "no-store" }),
  );
}

export async function getVoiceBenchmarks(): Promise<VoiceBenchmarkData> {
  return checked<VoiceBenchmarkData>(
    await fetch(`${API_URL}/api/v1/benchmarks/voice/latest`, { cache: "no-store" }),
  );
}

export async function compareChunks(query: string): Promise<LabResult> {
  return checked<LabResult>(
    await fetch(`${API_URL}/api/v1/lab/compare`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
    }),
  );
}

export async function streamRag(
  query: string,
  options: {
    language?: string;
    strategy?: ChunkStrategy;
    sttFinalizeMs?: number;
    signal?: AbortSignal;
    onStage: (stage: PipelineStage) => void;
  },
): Promise<RagResult> {
  const response = await fetch(`${API_URL}/api/v1/rag/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query,
      language: options.language,
      strategy: options.strategy ?? "hybrid",
      inspector: true,
      stt_finalize_ms: options.sttFinalizeMs,
    }),
    signal: options.signal,
  });
  if (!response.ok || !response.body) {
    throw new Error("The pipeline is unavailable.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let result: RagResult | null = null;

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split("\n\n");
    buffer = frames.pop() ?? "";
    for (const frame of frames) {
      const line = frame.split("\n").find((value) => value.startsWith("data: "));
      if (!line) continue;
      const event = JSON.parse(line.slice(6));
      if (event.event === "stage") options.onStage(event.stage as PipelineStage);
      if (event.event === "result") result = event.data as RagResult;
      if (event.event === "error") throw new Error(event.message);
    }
  }

  if (!result) throw new Error("The pipeline ended without a result.");
  return result;
}
