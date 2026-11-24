import { useMemo, useState } from "react";
import type { ProjectResponse } from "../types/contracts";
import { activityRegistry } from "../workspace/activityRegistry";
import type { ActivityId } from "../workspace/types";
import type { DraftRecord } from "../workspace/DraftStore";

export function ActivityCatalog({
  project,
  mode,
  drafts,
  onOpen,
  onClose,
}: {
  project: ProjectResponse;
  mode: "local" | "static";
  drafts?: Partial<Record<ActivityId, DraftRecord>>;
  onOpen: (id: ActivityId) => void;
  onClose: () => void;
}) {
  const [query, setQuery] = useState("");
  const activities = useMemo(() => {
    const needle = query.trim().toLowerCase();
    return activityRegistry.filter(
      (item) =>
        !needle ||
        `${item.title} ${item.family} ${item.description} ${item.keywords.join(" ")}`
          .toLowerCase()
          .includes(needle),
    );
  }, [query]);
  return (
    <section className="activity-catalog" aria-labelledby="catalog-title">
      <div className="focus-heading">
        <div>
          <p className="eyebrow">Focus workspace</p>
          <h1 id="catalog-title">New analysis</h1>
          <p>Choose one scientific activity. Opening a workspace never starts computation.</p>
        </div>
        <button className="button" onClick={onClose}>
          Close
        </button>
      </div>
      <label className="catalog-search">
        <span>Find an activity</span>
        <input
          autoFocus
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="Try reliability, text, regression, report…"
        />
      </label>
      <div className="catalog-grid">
        {activities.map((activity) => {
          const availability = activity.availability(project, mode);
          return (
            <article
              className={`catalog-card ${availability.enabled ? "" : "is-disabled"}`}
              key={activity.id}
            >
              <div>
                <span className="overline">{activity.family}</span>
                <h2>{activity.title}</h2>
                <p>{activity.description}</p>
              </div>
              <div className={`eligibility ${availability.enabled ? "ready" : "blocked"}`}>
                {availability.reason}
              </div>
              <button
                className="button primary"
                disabled={!availability.enabled}
                onClick={() => onOpen(activity.id)}
              >
                {drafts?.[activity.id] && drafts[activity.id]?.status !== "pristine"
                  ? `Resume ${activity.title} draft`
                  : `Open ${activity.title}`}
              </button>
            </article>
          );
        })}
      </div>
      {!activities.length && (
        <div className="empty-state">
          No activity matches “{query}”. Try a method, object, or workflow name.
        </div>
      )}
    </section>
  );
}
