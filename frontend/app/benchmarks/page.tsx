"use client";

import { useEffect, useState } from "react";

import { getBenchmarks, getVoiceBenchmarks } from "@/lib/api";
import type { BenchmarkData, VoiceBenchmarkData } from "@/lib/types";

const empty: BenchmarkData = {
  generated_at: null,
  status: "not_run",
  sample_count: 0,
  retrieval_quality_sample_count: 0,
  dataset: "ai4bharat/MSMARCO-XI",
  languages: [],
  latency_ms: { p50: null, p70: null, p100: null, average: null, min: null, max: null },
  retrieval_quality: { recall_at_5: null, recall_at_10: null, mrr_at_10: null, ndcg_at_10: null },
  pipeline_breakdown_ms: {
    stt_finalize: null,
    embedding: null,
    dense_retrieval: null,
    sparse_retrieval: null,
    fusion: null,
    generation: null,
    grounding_check: null,
  },
  strategies: [],
};

const emptyDistribution = {
  p50: null,
  p70: null,
  p100: null,
  average: null,
  min: null,
  max: null,
};

const emptyVoice: VoiceBenchmarkData = {
  generated_at: null,
  status: "not_run",
  sample_count: 0,
  languages: [],
  latency_ms: {
    stt_finalize: { ...emptyDistribution },
    online_rag: { ...emptyDistribution },
    speech_end_to_answer: { ...emptyDistribution },
    audio_start_to_answer: { ...emptyDistribution },
  },
  quality: { mean_cer: null, grounded_rate: null },
  target: { metric: "speech_end_to_answer.p100", limit_ms: 200 },
  target_met: null,
};

const strategyNames = [
  ["native", "Native Passage"],
  ["fixed_128", "Fixed 128"],
  ["fixed_256", "Fixed 256"],
  ["fixed_512", "Fixed 512"],
  ["sentence_window", "Sentence Window"],
  ["semantic", "Semantic"],
  ["parent_child", "Parent–Child"],
  ["hybrid", "Hybrid"],
] as const;

function value(input: number | null | undefined, suffix = "") {
  return input == null ? "—" : `${input.toFixed(input < 1 ? 3 : 1)}${suffix}`;
}

export default function BenchmarksPage() {
  const [data, setData] = useState<BenchmarkData>(empty);
  const [voice, setVoice] = useState<VoiceBenchmarkData>(emptyVoice);
  useEffect(() => {
    Promise.all([
      getBenchmarks().catch(() => empty),
      getVoiceBenchmarks().catch(() => emptyVoice),
    ]).then(([typedResult, voiceResult]) => {
      setData(typedResult);
      setVoice(voiceResult);
    });
  }, []);
  const realRun = data.status === "complete" && data.sample_count > 0;
  const realVoiceRun = voice.status === "complete" && voice.sample_count > 0;
  const metricLabels: Array<[keyof BenchmarkData["latency_ms"], string]> = [
    ["p50", "P50"], ["p70", "P70"], ["p100", "P100"], ["average", "AVERAGE"], ["min", "MIN"], ["max", "MAX"],
  ];
  return (
    <main className="bench-page page-shell">
      <header className="page-intro bench-intro">
        <div>
          <p className="page-kicker">BENCHMARKS / HONEST BY DEFAULT</p>
          <h1>NO VIBES.<br />JUST NUMBERS.</h1>
        </div>
        <p>Latency you can trust.<br />Retrieval quality you can verify.<br />No run, no number.</p>
      </header>

      <section className="metric-band" aria-labelledby="latency-title">
        <h2 id="latency-title">ONLINE RAG LATENCY / FINAL TRANSCRIPT → ANSWER</h2>
        <div className="metric-row">
          {metricLabels.map(([key, label]) => (
            <div key={key}><span>{label}</span><strong>{value(data.latency_ms[key], "ms")}</strong></div>
          ))}
          <div className="sample-metric"><span>SAMPLE COUNT</span><strong>{data.sample_count}</strong></div>
        </div>
        <div className="percentile-line"><span>0%</span><i /><span>50%</span><i /><span>100%</span></div>
      </section>

      <section className="metric-band" aria-labelledby="voice-latency-title">
        <h2 id="voice-latency-title">FULL VOICE LATENCY / LAST VOICED FRAME → GROUNDED ANSWER</h2>
        <div className="metric-row">
          <div><span>P50</span><strong>{value(voice.latency_ms.speech_end_to_answer.p50, "ms")}</strong></div>
          <div><span>P70</span><strong>{value(voice.latency_ms.speech_end_to_answer.p70, "ms")}</strong></div>
          <div><span>P100</span><strong>{value(voice.latency_ms.speech_end_to_answer.p100, "ms")}</strong></div>
          <div><span>STT P50</span><strong>{value(voice.latency_ms.stt_finalize.p50, "ms")}</strong></div>
          <div><span>RAG P50</span><strong>{value(voice.latency_ms.online_rag.p50, "ms")}</strong></div>
          <div className="sample-metric"><span>SAMPLE COUNT</span><strong>{voice.sample_count}</strong></div>
        </div>
        <div className="percentile-line">
          <span>MEASURED END TO END</span><i />
          <span>{voice.target_met === null ? "NOT RUN" : voice.target_met ? "P100 TARGET PASS" : "P100 TARGET MISS"}</span>
        </div>
      </section>

      <div className="bench-grid">
        <section className="quality-panel">
          <h2>RETRIEVAL QUALITY</h2>
          <p>{data.retrieval_quality_sample_count} LABELED QUERIES</p>
          <div className="quality-values">
            <div><span>Recall@5</span><strong>{value(data.retrieval_quality.recall_at_5)}</strong></div>
            <div><span>Recall@10</span><strong>{value(data.retrieval_quality.recall_at_10)}</strong></div>
            <div><span>MRR@10</span><strong>{value(data.retrieval_quality.mrr_at_10)}</strong></div>
            <div><span>nDCG@10</span><strong>{value(data.retrieval_quality.ndcg_at_10)}</strong></div>
          </div>
          <h2>CHUNKING STRATEGY</h2>
          <div className="benchmark-table">
            <div className="benchmark-row benchmark-columns"><span>STRATEGY</span><span>Recall@5</span><span>MRR@10</span><span>LATENCY</span></div>
            {strategyNames.map(([key, name]) => {
              const strategy = data.strategies.find((item) => item.strategy === key);
              return <div className="benchmark-row" key={key}><span>{name}</span><span>{value(strategy?.recall_at_5)}</span><span>{value(strategy?.mrr_at_10)}</span><span>{value(strategy?.latency_ms, "ms")}</span></div>;
            })}
          </div>
        </section>

        <section className="breakdown-panel">
          <h2>PIPELINE BREAKDOWN</h2>
          <div className="breakdown-chart">
            {Object.entries(data.pipeline_breakdown_ms).map(([label, duration]) => {
              const max = Math.max(...Object.values(data.pipeline_breakdown_ms).filter((item): item is number => item != null), 1);
              return (
                <div className="breakdown-row" key={label}>
                  <span>{label.replaceAll("_", " ")}</span>
                  <i style={{ width: duration == null ? "0%" : `${Math.max(3, (duration / max) * 90)}%` }} className={duration == null ? "placeholder" : ""} />
                  <b>{value(duration, "ms")}</b>
                </div>
              );
            })}
          </div>
        </section>
      </div>

      <section className={`run-status ${realRun ? "complete" : "not-run"}`}>
        <span>TEXT RUN</span><strong>{realRun ? new Date(data.generated_at as string).toLocaleString() : "NOT YET RUN"}</strong>
        <code>benchmarks/latest.json</code>
        <p>{realRun ? `${data.sample_count} QUERIES / ${data.languages.join(", ")}` : "VALUES APPEAR AFTER A REAL RUN."}</p>
      </section>
      <section className={`run-status ${realVoiceRun ? "complete" : "not-run"}`}>
        <span>VOICE RUN</span><strong>{realVoiceRun ? new Date(voice.generated_at as string).toLocaleString() : "NOT YET RUN"}</strong>
        <code>benchmarks/voice-latest.json</code>
        <p>
          {realVoiceRun
            ? `${voice.sample_count} VOICE QUERIES / CER ${value(voice.quality.mean_cer)} / GROUNDED ${value(voice.quality.grounded_rate)}`
            : "GENERATE SARVAM FIXTURES AND RUN THE PUBLIC-API VOICE HARNESS."}
        </p>
      </section>
    </main>
  );
}
