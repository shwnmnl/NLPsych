// Shared helpers for running the robustness checks attached to a topic solution.
import type { StructureStabilitySpec } from "../types/contracts";

export interface SizeSearchRow {
  min_cluster_size: number;
  topics_mean: number;
  topics_min: number;
  topics_max: number;
  unassigned_fraction: number;
  seed_agreement: number;
  pareto_candidate?: boolean;
}

/**
 * The size "Find it for me" fits: among the sizes whose topics agree most across seeds (within
 * .02 of the best) and leave the fewest responses out (within 2 points), the middle one. The
 * middle of a consistent range sits away from the edges where the solution starts to change.
 */
export function chooseTopicSize(rows: SizeSearchRow[]): { size: number; reason: string } | null {
  // A size that finds fewer than two topics, or leaves most responses out, is never a solution,
  // however consistent it is (no topics at all agree perfectly across seeds).
  const usable = rows.filter(
    (row) =>
      Number.isFinite(row.seed_agreement) && row.topics_min >= 2 && row.unassigned_fraction <= 0.5,
  );
  if (!usable.length) return null;
  const best = Math.max(...usable.map((row) => row.seed_agreement));
  const agreeing = usable.filter((row) => row.seed_agreement >= best - 0.02);
  const fewest = Math.min(...agreeing.map((row) => row.unassigned_fraction));
  const chosen = agreeing
    .filter((row) => row.unassigned_fraction <= fewest + 0.02)
    .sort((a, b) => a.min_cluster_size - b.min_cluster_size);
  const pick = chosen[Math.floor((chosen.length - 1) / 2)];
  const range =
    chosen.length > 1
      ? `sizes ${chosen[0].min_cluster_size}–${chosen.at(-1)!.min_cluster_size} were equally consistent`
      : `size ${pick.min_cluster_size} was the most consistent`;
  return {
    size: pick.min_cluster_size,
    reason: `${range} across seeds (agreement ${pick.seed_agreement.toFixed(2)}, ${Math.round(
      pick.unassigned_fraction * 100,
    )}% left out); using ${pick.min_cluster_size}.`,
  };
}

export function stabilityRequest(
  analysisId: string,
  {
    seed,
    runs,
    kind,
    revision,
  }: { seed: number; runs: number; kind: "seed" | "bootstrap"; revision: number },
): StructureStabilitySpec {
  return {
    analysis_id: analysisId,
    name: `Stability · ${runs} ${kind === "seed" ? "other seeds" : "resampled datasets"}`,
    reruns: Array.from({ length: Math.min(8, Math.max(1, runs)) }, (_, index) => ({
      kind,
      random_state: seed + index + 1,
      parameters: {},
    })),
    max_embedding_bytes: 256 * 1024 * 1024,
    expected_revision: revision,
  };
}
