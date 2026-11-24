import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { DataSource } from "../services/dataSource";
import type { StructureRunSpec } from "../types/contracts";
import { TopicSolutionSearch } from "./TopicSolutionSearch";

const spec = {
  representation_id: "representation:1",
  name: "Topics · essays",
  cluster_reduce_method: "umap",
  expected_revision: 3,
} as unknown as StructureRunSpec;

describe("TopicSolutionSearch", () => {
  it("shows the trade-offs and fills the form with a chosen size without fitting", async () => {
    const records = [
      {
        min_cluster_size: 18,
        topics_min: 20,
        topics_max: 23,
        unassigned_fraction: 0.29,
        coherence_npmi: -0.05,
        seed_agreement: 0.68,
        pareto_candidate: true,
      },
      {
        min_cluster_size: 56,
        topics_min: 2,
        topics_max: 2,
        unassigned_fraction: 0.09,
        coherence_npmi: 0.07,
        seed_agreement: 0.89,
        pareto_candidate: false,
      },
    ];
    const searchStructure = vi.fn(async () => ({
      tables: { summary: { rows: 2, columns: [], truncated: false, records } },
      figures: {},
    }));
    const onUse = vi.fn();
    render(
      <TopicSolutionSearch
        source={{ searchStructure } as unknown as DataSource}
        spec={spec}
        disabled={false}
        onUse={onUse}
        onChanged={async () => undefined}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Compare candidate sizes" }));
    expect(await screen.findByText("20–23")).toBeInTheDocument();
    // The search always starts from the automatic default, whatever the form says.
    expect(searchStructure).toHaveBeenCalledWith(
      expect.objectContaining({
        hdbscan_min_cluster_size: null,
        representation_id: "representation:1",
      }),
    );
    expect(screen.getByText("29%")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Use · shortlisted" }));
    expect(onUse).toHaveBeenCalledWith(18);
  });
});
