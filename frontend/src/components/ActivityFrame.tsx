import type { ReactNode } from "react";
import { activityById } from "../workspace/activityRegistry";
import type { ActivityId, DraftStatus } from "../workspace/types";

export function ActivityFrame({
  activityId,
  status,
  savedResultId,
  onDiscard,
  onOpenResult,
  children,
}: {
  activityId: ActivityId;
  status?: DraftStatus;
  savedResultId?: string;
  onDiscard?: () => void;
  onOpenResult: (id: string) => void;
  children: ReactNode;
}) {
  const activity = activityById(activityId);
  return (
    <section className="activity-frame" data-activity={activityId}>
      <div className="activity-frame-bar">
        <div>
          <span className="activity-family">{activity.family}</span>
        </div>
        <div className="activity-frame-actions">
          {status && (
            <span className={`draft-status ${status}`}>
              {status === "pristine" ? "No draft changes" : `${status} draft`}
            </span>
          )}
          {savedResultId && (
            <button className="button small" onClick={() => onOpenResult(savedResultId)}>
              Open saved result
            </button>
          )}
          {onDiscard && status && status !== "pristine" && (
            <button className="button small danger" onClick={onDiscard}>
              Discard draft
            </button>
          )}
        </div>
      </div>
      {children}
    </section>
  );
}
