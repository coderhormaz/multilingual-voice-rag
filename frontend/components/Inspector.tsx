import type { LatencyTrace, RagResult } from "@/lib/types";

const labels: Array<[keyof LatencyTrace, string]> = [
  ["stt_finalize", "STT finalize"],
  ["embedding", "Embedding"],
  ["dense_retrieval", "Dense retrieval"],
  ["sparse_retrieval", "Sparse retrieval"],
  ["fusion", "Fusion"],
  ["generation", "Generation"],
  ["grounding_check", "Grounding check"],
];

function fmt(value: number | null) {
  return value === null ? "—" : `${value.toFixed(1)}ms`;
}

export function Inspector({ result }: { result: RagResult }) {
  const max = Math.max(result.latency.total, 1);
  const timings = labels.map(([key, label], index) => {
    const value = result.latency[key];
    const numeric = value ?? 0;
    const previous = labels
      .slice(0, index)
      .reduce((sum, [previousKey]) => sum + (result.latency[previousKey] ?? 0), 0);
    return {
      key,
      label,
      value,
      numeric,
      left: (previous / max) * 100,
      width: Math.max((numeric / max) * 100, numeric > 0 ? 1 : 0),
    };
  });
  return (
    <section className="inspector" aria-labelledby="inspector-title">
      <div className="inspector-head">
        <h2 id="inspector-title">INSPECT SIGNAL</h2>
        <span className="switch-on" aria-label="Inspector enabled">
          <i /> ON
        </span>
        <span className="trace-id">TRACE / {result.trace_id}</span>
      </div>
      <div className="inspector-grid">
        <ol className="trace-labels">
          <li><span>01</span> Transcript</li>
          <li><span>02</span> Language / {result.language}</li>
          <li><span>03</span> Retrieval</li>
          <li><span>04</span> Generation</li>
          <li><span>05</span> Grounding / {result.grounded ? "PASS" : "ABSTAIN"}</li>
        </ol>
        <div className="waterfall" aria-label="Pipeline latency waterfall">
          <div className="waterfall-axis"><span>0</span><span>{Math.round(max / 2)}</span><span>{Math.round(max)}ms</span></div>
          {timings.map(({ key, label, value, numeric, left, width }) => {
            return (
              <div className="waterfall-row" key={key}>
                <span>{label}</span>
                <div className="waterfall-track">
                  {value !== null && numeric > 0 && (
                    <i style={{ left: `${Math.min(left, 97)}%`, width: `${Math.min(width, 100 - left)}%` }} />
                  )}
                </div>
                <b>{fmt(value)}</b>
              </div>
            );
          })}
          <div className="waterfall-total"><span>Total</span><b>{fmt(result.latency.total)}</b></div>
          {result.latency.stt_finalize !== null && (
            <div className="waterfall-total"><span>RAG only</span><b>{fmt(result.latency.rag_total)}</b></div>
          )}
        </div>
        <div className="top-passages">
          <h3>TOP PASSAGES</h3>
          {result.sources.slice(0, 4).map((source, index) => (
            <div className="mini-source" key={`${source.passage_id}-${index}`}>
              <span>{index + 1}</span>
              <p>{source.passage}</p>
              <b>{source.retrieval_score.toFixed(3)}</b>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
