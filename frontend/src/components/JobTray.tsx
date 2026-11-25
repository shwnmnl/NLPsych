import { useEffect, useState } from "react";
import type { Records } from "../workspace/DraftStore";
import { elapsed, useJobs } from "../workspace/JobStore";
import type { ActivityId } from "../workspace/types";

/** Header chips: what is running now, and what just finished, with a way back to it. */
export function JobTray({
  projectInstanceId,
  drafts,
  onOpen,
}: {
  projectInstanceId: string;
  drafts: Records;
  onOpen: (activityId: ActivityId, resultId?: string) => void;
}) {
  const { running, finished, dismiss } = useJobs();
  const [now, setNow] = useState(Date.now());
  const active = Object.values(running).filter(
    (job) => job.label && job.scope.startsWith(`${projectInstanceId}:`),
  );
  const done = finished.filter((job) => job.projectInstanceId === projectInstanceId);
  useEffect(() => {
    if (!active.length) return;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [active.length]);
  if (!active.length && !done.length) return null;
  return (
    <div className="job-tray" role="status" aria-live="polite">
      {active.map((job) => (
        <button
          key={job.scope}
          className="job-chip running"
          title="Running on this computer. You can keep working; it continues in the background."
          onClick={() => onOpen(job.activityId)}
        >
          <i aria-hidden="true" />
          {job.label} · {elapsed(job.startedAt, now)}
        </button>
      ))}
      {done.map((job) => {
        const record = drafts[projectInstanceId]?.[job.activityId];
        const failed = record?.status === "error";
        return (
          <span key={job.id} className={`job-chip ${failed ? "failed" : "done"}`}>
            <button
              onClick={() => {
                dismiss(job.id);
                onOpen(job.activityId, failed ? undefined : record?.savedResultId);
              }}
            >
              {failed ? "Failed" : "Done"}: {job.label} · {failed ? "See why" : "Open"}
            </button>
            <button
              className="job-dismiss"
              aria-label={`Dismiss ${job.label}`}
              onClick={() => dismiss(job.id)}
            >
              ×
            </button>
          </span>
        );
      })}
    </div>
  );
}
