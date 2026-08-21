import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { PipelineRail } from "./PipelineRail";

describe("PipelineRail", () => {
  it("exposes the real current pipeline state", () => {
    render(<PipelineRail current="retrieving" />);
    expect(screen.getByLabelText("Pipeline status: retrieving")).toBeInTheDocument();
    expect(screen.getByText("RETRIEVING").closest("li")).toHaveClass("current");
    expect(screen.getByText("TRANSCRIBING").closest("li")).toHaveClass("done");
  });
});

