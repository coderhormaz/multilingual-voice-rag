"use client";

import { FormEvent, useMemo, useState } from "react";

import { compareChunks } from "@/lib/api";
import type { ChunkStrategy, LabResult } from "@/lib/types";

const strategies: Array<{ key: ChunkStrategy; label: string }> = [
  { key: "native", label: "Native Passage" },
  { key: "fixed_128", label: "Fixed 128" },
  { key: "fixed_256", label: "Fixed 256" },
  { key: "semantic", label: "Semantic" },
  { key: "parent_child", label: "Parent–Child" },
  { key: "hybrid", label: "Hybrid" },
];

export default function LabPage() {
  const [query, setQuery] = useState("What was the immediate impact of the Manhattan Project?");
  const [active, setActive] = useState<ChunkStrategy>("native");
  const [result, setResult] = useState<LabResult | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const selected = useMemo(() => result?.strategies.find((strategy) => strategy.strategy === active), [active, result]);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setRunning(true);
    setError(null);
    try {
      const response = await compareChunks(query);
      setResult(response);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Comparison failed.");
    } finally {
      setRunning(false);
    }
  };

  return (
    <main className="lab-page page-shell">
      <header className="lab-head">
        <div><p className="page-kicker">CHUNKING LAB</p><h1>SAME QUERY.<br />DIFFERENT CUTS.</h1></div>
        <form onSubmit={submit}>
          <label htmlFor="lab-query">QUERY</label>
          <textarea id="lab-query" rows={3} value={query} onChange={(event) => setQuery(event.target.value)} />
          <button type="submit" disabled={running}>{running ? "RUNNING…" : "RUN COMPARISON"} <span>→</span></button>
        </form>
      </header>
      <div className="strategy-tabs" role="tablist" aria-label="Chunking strategies">
        {strategies.map((strategy) => (
          <button key={strategy.key} role="tab" aria-selected={active === strategy.key} className={active === strategy.key ? "active" : ""} onClick={() => setActive(strategy.key)}>
            {strategy.label}
          </button>
        ))}
      </div>
      {error && <p className="lab-error" role="alert">{error}</p>}
      <section className="lab-results" aria-live="polite">
        <div className="lab-results-title"><h2>RETRIEVED CHUNKS</h2><span>{selected ? `${selected.latency_ms.toFixed(1)}ms` : "RUN TO MEASURE"}</span></div>
        <div className="lab-table">
          {(selected?.results ?? [null, null, null]).map((source, index) => (
            <article className="chunk-row" key={source?.passage_id ?? index}>
              <div className="chunk-rank"><span>RANK</span><strong>{String(index + 1).padStart(2, "0")}</strong></div>
              <div className="chunk-copy">
                <p>{source?.passage ?? "Retrieved passage text appears here after a real comparison run."}</p>
                {source?.parent_passage && <details><summary>EXPAND PARENT PASSAGE</summary><p>{source.parent_passage}</p></details>}
              </div>
              <dl className="chunk-diagnostics">
                <div><dt>SCORE</dt><dd>{source ? source.retrieval_score.toFixed(3) : "—"}</dd></div>
                <div><dt>RELEVANT</dt><dd>{source?.relevance == null ? "—" : source.relevance ? "YES" : "NO"}</dd></div>
                <div><dt>LANGUAGE</dt><dd>{source?.language ?? "—"}</dd></div>
                <div><dt>CHUNK STRATEGY</dt><dd>{source?.chunking_strategy.replaceAll("_", " ") ?? active.replaceAll("_", " ")}</dd></div>
                <div><dt>PASSAGE ID</dt><dd>{source?.passage_id ?? "—"}</dd></div>
                <div><dt>QUERY ID</dt><dd>{source?.query_id ?? "—"}</dd></div>
              </dl>
            </article>
          ))}
        </div>
      </section>
      <p className="evaluation-note">RELEVANCE LABELS ARE EVALUATION-ONLY. THEY ARE NEVER EMBEDDED OR SEARCHED.</p>
    </main>
  );
}

