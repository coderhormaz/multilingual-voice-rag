"use client";

import { AnimatePresence, motion } from "framer-motion";
import { useState } from "react";

import type { RagResult } from "@/lib/types";
import { Inspector } from "./Inspector";

const languageNames: Record<string, string> = {
  en: "English",
  hi: "Hindi",
  mr: "Marathi",
  gu: "Gujarati",
  ta: "Tamil",
  te: "Telugu",
  bn: "Bengali",
  kn: "Kannada",
  ml: "Malayalam",
  pa: "Punjabi",
  ur: "Urdu",
};

export function ResultView({ result, onReset }: { result: RagResult; onReset: () => void }) {
  const [receiptsOpen, setReceiptsOpen] = useState(true);
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const found = result.signal === "found";
  const latency = Math.round(result.latency.total);
  const latencyLabel = result.latency.stt_finalize === null ? "RAG LATENCY" : "VOICE E2E";
  return (
    <motion.section
      className={`result-view ${found ? "found" : "no-signal"}`}
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      id="result"
    >
      <div className="result-main">
        <div className="answer-column">
          <p className="section-label">{found ? "VERIFIED OUTPUT" : "GUARDRAIL TRIGGERED"}</p>
          <h1>{found ? "SIGNAL FOUND." : "NO SIGNAL."}</h1>
          <div className="answer-block">
            <span>ANSWER</span>
            <p>{found ? result.answer : result.reason}</p>
          </div>
          <div className="source-heading">
            <h2>SOURCES</h2>
            <button type="button" onClick={() => setReceiptsOpen((value) => !value)}>
              {receiptsOpen ? "HIDE THE RECEIPTS" : "SHOW THE RECEIPTS"} <span>{receiptsOpen ? "↑" : "↓"}</span>
            </button>
          </div>
          <AnimatePresence initial={false}>
            {receiptsOpen && (
              <motion.div
                className="sources-table"
                initial={{ height: 0, opacity: 0 }}
                animate={{ height: "auto", opacity: 1 }}
                exit={{ height: 0, opacity: 0 }}
              >
                <div className="source-row source-columns">
                  <span>#</span><span>PASSAGE</span><span>LANGUAGE</span><span>SCORE</span><span>CHUNK STRATEGY</span>
                </div>
                {result.sources.length ? result.sources.map((source, index) => (
                  <details className="source-row" key={`${source.passage_id}-${index}`}>
                    <summary>
                      <span>{String(index + 1).padStart(2, "0")}</span>
                      <span>{source.passage}</span>
                      <span>{languageNames[source.language] ?? source.language}</span>
                      <span>{source.retrieval_score.toFixed(3)}</span>
                      <span>{source.chunking_strategy.replaceAll("_", " ")}</span>
                    </summary>
                    <div className="source-meta">
                      <span>PASSAGE ID / {source.passage_id}</span>
                      <span>QUERY ID / {source.query_id ?? "—"}</span>
                      <span>SOURCE / {source.source_lang}</span>
                      <span>TARGET / {source.target_lang || "—"}</span>
                      <span>DENSE RANK / {source.dense_rank ?? "—"}</span>
                      <span>SPARSE RANK / {source.sparse_rank ?? "—"}</span>
                    </div>
                  </details>
                )) : <p className="empty-sources">No passages cleared the evidence threshold.</p>}
              </motion.div>
            )}
          </AnimatePresence>
        </div>
        <aside className="verdict-rail">
          <div><span>GROUNDING</span><strong>{result.grounded ? "PASS" : "ABSTAIN"}</strong></div>
          <div><span>LANGUAGE</span><strong>{languageNames[result.language] ?? result.language}</strong></div>
          <div><span>{latencyLabel}</span><strong>{latency}<small>ms</small></strong></div>
          <div><span>TARGET</span><strong className={latency > 200 ? "over-target" : ""}>&lt;200<small>ms</small></strong></div>
          <div><span>CONFIDENCE</span><strong>{Math.round(result.confidence * 100)}<small>%</small></strong></div>
        </aside>
      </div>
      <div className="result-actions">
        <button className="primary-action" type="button" onClick={onReset}>ASK AGAIN <span>→</span></button>
        <button className={`inspector-toggle ${inspectorOpen ? "on" : ""}`} type="button" onClick={() => setInspectorOpen((value) => !value)}>
          INSPECT SIGNAL <i /> {inspectorOpen ? "ON" : "OFF"}
        </button>
      </div>
      {inspectorOpen && <Inspector result={result} />}
    </motion.section>
  );
}
