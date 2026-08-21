const stages = [
  ["01", "MIC + VAD", "Voice Input", "16kHz PCM · auto-stop"],
  ["02", "SARVAM STT", "Speech-to-Text", "Saaras v4 · END_SPEECH"],
  ["03", "QUERY", "Query Processing", "clean · detect · validate"],
  ["04", "EMBEDDING", "Multilingual vector", "warm E5 / ONNX"],
  ["05", "QDRANT RRF", "Context Selection", "one server-side batch"],
  ["06", "GENERATOR", "Answer Generation", "evidence only"],
  ["07", "VALIDATOR", "Grounding Check", "support or abstain"],
];

export default function ArchitecturePage() {
  return (
    <main className="architecture-page page-shell">
      <header className="architecture-intro"><p className="page-kicker">ARCHITECTURE</p><h1>FROM VOICE<br />TO VERDICT.</h1></header>
      <section className="architecture-flow" aria-label="SIGNAL pipeline architecture">
        {stages.map(([number, name, label, detail], index) => (
          <div className="architecture-step-wrap" key={name}>
            <article className="architecture-step">
              <span>{number}</span><div className="architecture-icon" aria-hidden="true">{index === 0 ? "◉" : index === 6 ? "✓" : "↯"}</div>
              <h2>{name}</h2><h3>{label}</h3><p>{detail}</p>
              {name === "EMBEDDING" && (
                <div className="retrieval-split"><b>DENSE / E5</b><b>SPARSE / IDF</b></div>
              )}
            </article>
            {index < stages.length - 1 && <span className="flow-arrow" aria-hidden="true">→</span>}
          </div>
        ))}
        <div className="verdict-branches">
          <article className="answer-branch"><span>08A</span><strong>ANSWER</strong><p>Grounded answer + sources</p></article>
          <article className="abstain-branch"><span>08B</span><strong>ABSTAIN</strong><p>Low evidence / unsafe</p></article>
        </div>
      </section>
      <section className="guardrail-strip">
        <article><span>01</span><h2>LOW EVIDENCE</h2><p>Insufficient retrieval confidence triggers NO SIGNAL.</p></article>
        <article><span>02</span><h2>PROMPT INJECTION PROTECTED</h2><p>Retrieved passages are treated as untrusted data.</p></article>
        <article><span>03</span><h2>VOICE-E2E TRACE</h2><p>Last voiced frame, STT finalize, RAG, and answer share one trace.</p></article>
        <article><span>04</span><h2>RETRIES + TIMEOUTS</h2><p>Bounded retry and cancellation keep failure safe.</p></article>
        <article><span>05</span><h2>SECRETS STAY SERVER-SIDE</h2><p>Sarvam and generation keys never reach the browser.</p></article>
      </section>
      <ol className="plain-pipeline">
        {["Voice Input", "Speech-to-Text", "Query Processing", "Retrieval", "Context Selection", "Answer Generation", "Grounding Check", "Final Answer + Sources"].map((item) => <li key={item}>{item}</li>)}
      </ol>
    </main>
  );
}
