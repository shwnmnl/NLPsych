import { describe, expect, it } from "vitest";
import { chooseTopicSize, stabilityRequest } from "./structureRuns";

const row = (size: number, agreement: number, unassigned: number, topics = 3) => ({
  min_cluster_size: size,
  topics_mean: topics,
  topics_min: topics,
  topics_max: topics,
  unassigned_fraction: unassigned,
  seed_agreement: agreement,
});

describe("chooseTopicSize", () => {
  it("fits the middle of the most consistent range of sizes", () => {
    const rows = [
      row(2, 1, 0),
      row(4, 1, 0),
      row(5, 1, 0),
      row(8, 1, 0),
      row(10, 1, 0),
      row(15, 0.75, 0.08, 2),
    ];
    expect(chooseTopicSize(rows)?.size).toBe(5);
  });

  it("prefers agreement across seeds, then fewer responses left out", () => {
    const rows = [row(3, 0.6, 0), row(6, 0.95, 0.3), row(9, 0.94, 0.05), row(12, 0.8, 0)];
    const choice = chooseTopicSize(rows);
    expect(choice?.size).toBe(9);
    expect(choice?.reason).toContain("using 9");
  });

  it("never picks a size that finds no topics, however consistent", () => {
    const rows = [
      row(2, 0.68, 0, 12),
      row(5, 0.67, 0.12),
      row(10, 0.74, 0.28, 2),
      row(15, 1, 1, 0),
    ];
    expect(chooseTopicSize(rows)?.size).toBe(10);
  });

  it("returns nothing without usable rows", () => {
    expect(chooseTopicSize([])).toBeNull();
  });
});

describe("stabilityRequest", () => {
  it("asks for distinct seeds and caps refits at the server limit", () => {
    const request = stabilityRequest("topics-1", { seed: 42, runs: 12, kind: "seed", revision: 3 });
    expect(request.reruns).toHaveLength(8);
    expect(new Set(request.reruns.map((item) => item.random_state)).size).toBe(8);
    expect(request.reruns.every((item) => item.random_state !== 42)).toBe(true);
  });
});
