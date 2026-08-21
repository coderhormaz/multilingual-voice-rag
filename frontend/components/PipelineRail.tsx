import type { PipelineStage } from "@/lib/types";

const stages: Array<{ key: PipelineStage; label: string }> = [
  { key: "listening", label: "LISTENING" },
  { key: "transcribing", label: "TRANSCRIBING" },
  { key: "retrieving", label: "RETRIEVING" },
  { key: "generating", label: "GENERATING" },
  { key: "verifying", label: "VERIFYING" },
  { key: "complete", label: "COMPLETE" },
];

export function PipelineRail({ current }: { current: PipelineStage }) {
  const currentIndex = stages.findIndex((stage) => stage.key === current);
  return (
    <ol className="pipeline-rail" aria-label={`Pipeline status: ${current}`}>
      {stages.map((stage, index) => (
        <li
          key={stage.key}
          className={index === currentIndex ? "current" : index < currentIndex ? "done" : ""}
        >
          <span className="stage-number">{String(index + 1).padStart(2, "0")}</span>
          <span>{stage.label}</span>
          {index < stages.length - 1 && <span className="stage-arrow">→</span>}
        </li>
      ))}
    </ol>
  );
}

