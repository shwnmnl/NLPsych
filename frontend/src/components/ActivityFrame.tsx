import type { ReactNode } from "react";
import { humanize } from "./labels";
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
  // The bar appears only when it has something to act on; a fresh form needs no status strip.
  const changed = Boolean(status && status !== "pristine");
  return (
    <section className="activity-frame" data-activity={activityId}>
      {(changed || savedResultId) && (
        <div className="activity-frame-bar">
          {changed && (
            <span className={`draft-status ${status}`}>
              {status === "modified" ? "Unsaved changes" : humanize(String(status))}
            </span>
          )}
          <div className="activity-frame-actions">
            {savedResultId && (
              <button className="button small" onClick={() => onOpenResult(savedResultId)}>
                Open saved result
              </button>
            )}
            {onDiscard && changed && (
              <button className="button small danger" onClick={onDiscard}>
                Discard changes
              </button>
            )}
          </div>
        </div>
      )}
      {children}
    </section>
  );
}
