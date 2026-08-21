export type PipelineStage =
  | "ready"
  | "listening"
  | "transcribing"
  | "retrieving"
  | "generating"
  | "verifying"
  | "complete";

export type ChunkStrategy =
  | "native"
  | "fixed_128"
  | "fixed_256"
  | "fixed_512"
  | "sentence_window"
  | "semantic"
  | "parent_child"
  | "hybrid";

export interface LatencyTrace {
  stt_finalize: number | null;
  embedding: number;
  dense_retrieval: number;
  sparse_retrieval: number;
  fusion: number;
  generation: number;
  grounding_check: number;
  rag_total: number;
  total: number;
}

export interface Source {
  passage: string;
  language: string;
  retrieval_score: number;
  chunking_strategy: string;
  passage_id: string;
  query_id: number | null;
  source_lang: string;
  target_lang: string;
  dense_rank: number | null;
  sparse_rank: number | null;
  parent_passage: string | null;
  relevance: number | null;
}

export interface RagResult {
  answer: string;
  language: string;
  grounded: boolean;
  confidence: number;
  signal: "found" | "none";
  reason: string | null;
  sources: Source[];
  latency: LatencyTrace;
  trace_id: string;
  states: Exclude<PipelineStage, "ready">[];
}

export interface Readiness {
  status: "ready" | "unavailable";
  retrieval: "qdrant_local" | "qdrant_remote" | "unavailable";
  embeddings: "onnx_multilingual" | "unavailable";
  stt: "configured" | "missing_key";
  generation: "remote" | "extractive";
  details: string[];
}

export interface BenchmarkData {
  generated_at: string | null;
  status: "not_run" | "complete";
  sample_count: number;
  retrieval_quality_sample_count: number;
  dataset: string;
  languages: string[];
  latency_ms: Record<"p50" | "p70" | "p100" | "average" | "min" | "max", number | null>;
  retrieval_quality: Record<"recall_at_5" | "recall_at_10" | "mrr_at_10" | "ndcg_at_10", number | null>;
  pipeline_breakdown_ms: Record<string, number | null>;
  strategies: Array<{
    strategy: string;
    recall_at_5: number;
    recall_at_10: number;
    mrr_at_10: number;
    ndcg_at_10: number;
    latency_ms: number;
  }>;
}

export interface VoiceBenchmarkData {
  generated_at: string | null;
  status: "not_run" | "complete";
  sample_count: number;
  languages: string[];
  latency_ms: Record<
    "stt_finalize" | "online_rag" | "speech_end_to_answer" | "audio_start_to_answer",
    Record<"p50" | "p70" | "p100" | "average" | "min" | "max", number | null>
  >;
  quality: {
    mean_cer: number | null;
    grounded_rate: number | null;
  };
  target: { metric: string; limit_ms: number };
  target_met: boolean | null;
}

export interface LabResult {
  query: string;
  trace_id: string;
  strategies: Array<{
    strategy: ChunkStrategy;
    latency_ms: number;
    results: Source[];
  }>;
}
