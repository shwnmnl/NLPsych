import type { DraftStatus, ActivityId } from "../workspace/types";
import { activityById } from "../workspace/activityRegistry";
import type {
  FigureResponse,
  ObjectDetailResponse,
  Observation,
  ProjectObject,
  TextField,
} from "../types/contracts";

export type InspectorContext =
  | {
      kind: "dataset";
      activeObject?: ProjectObject;
      selected?: Observation;
      selectedField?: ProjectObject;
      textField: string;
      textFields: TextField[];
      view: string;
      figure: FigureResponse | null;
      effectiveN: number;
      distinctParticipants?: number | null;
    }
  | { kind: "saved"; detail?: ObjectDetailResponse; activeObject?: ProjectObject }
  | { kind: "activity"; activityId: ActivityId; status?: DraftStatus }
  | { kind: "figure"; activeObject?: ProjectObject }
  | { kind: "collection"; label: string };

export function Inspector({
  context,
  onOpenObject,
}: {
  context: InspectorContext;
  onOpenObject?: (id: string) => void;
}) {
  return (
    <aside id="context-inspector" className="inspector" aria-label="Context inspector">
      <div className="inspector-title">
        <strong>Context inspector</strong>
        <span className="live-dot">Active view</span>
      </div>
      {context.kind === "saved" && (
        <SavedContext
          detail={context.detail}
          activeObject={context.activeObject}
          onOpenObject={onOpenObject}
        />
      )}
      {context.kind === "dataset" && <DatasetContext context={context} />}
      {context.kind === "activity" && (
        <>
          <hr />
          <p className="overline">Analysis activity</p>
          <h2>{activityById(context.activityId).title}</h2>
          <p className="muted small">{activityById(context.activityId).description}</p>
          <dl className="details">
            <div>
              <dt>Draft state</dt>
              <dd>{context.status ?? "pristine"}</dd>
            </div>
            <div>
              <dt>Execution</dt>
              <dd>Only explicit Run actions compute</dd>
            </div>
          </dl>
        </>
      )}
      {context.kind === "figure" && (
        <>
          <hr />
          <p className="overline">Figure workspace</p>
          <h2>{context.activeObject?.name ?? "Saved figure"}</h2>
          <p className="muted small">Presentation controls do not alter the source analysis.</p>
        </>
      )}
      {context.kind === "collection" && (
        <>
          <hr />
          <p className="overline">Workspace collection</p>
          <h2>{context.label}</h2>
          <p className="muted small">Choose an object or activity to see its exact context.</p>
        </>
      )}
    </aside>
  );
}

function SavedContext({
  detail,
  activeObject,
  onOpenObject,
}: {
  detail?: ObjectDetailResponse;
  activeObject?: ProjectObject;
  onOpenObject?: (id: string) => void;
}) {
  return (
    <>
      <hr />
      <p className="overline">Saved object</p>
      <h2>{detail?.object.name ?? activeObject?.name ?? "Loading object…"}</h2>
      <p className="muted small">{detail?.view.purpose ?? activeObject?.description}</p>
      {detail && (
        <>
          <dl className="details">
            <div>
              <dt>Scientific subtype</dt>
              <dd>{detail.analysis_type.replaceAll("_", " ")}</dd>
            </div>
            <div>
              <dt>Status</dt>
              <dd>{detail.object.status}</dd>
            </div>
            <div>
              <dt>Related objects</dt>
              <dd>{detail.view.related.length}</dd>
            </div>
          </dl>
          {detail.view.related.slice(0, 5).map((related) => (
            <button
              key={related.id}
              className="button small inspector-action"
              onClick={() => onOpenObject?.(related.id)}
            >
              Open {related.name}
            </button>
          ))}
          {detail.view.notices.map((notice) => (
            <div className="callout" key={notice}>
              {notice}
            </div>
          ))}
        </>
      )}
    </>
  );
}

function DatasetContext({ context }: { context: Extract<InspectorContext, { kind: "dataset" }> }) {
  const fieldLabel =
    context.textFields.find((field) => field.id === context.textField)?.label ?? context.textField;
  return (
    <>
      <hr />
      <p className="overline">Dataset context</p>
      <h2>{context.activeObject?.name ?? "Source observations"}</h2>
      <dl className="details">
        <div>
          <dt>Effective observations</dt>
          <dd>{context.effectiveN}</dd>
        </div>
        <div>
          <dt>Distinct participants</dt>
          <dd>{context.distinctParticipants ?? "Not identified"}</dd>
        </div>
        <div>
          <dt>Current view</dt>
          <dd>{context.view}</dd>
        </div>
      </dl>
      {context.selectedField && (
        <>
          <hr />
          <p className="overline">Selected field</p>
          <h2>{context.selectedField.name}</h2>
          <p className="muted small">{context.selectedField.description}</p>
          <dl className="details">
            <div>
              <dt>Object kind</dt>
              <dd>{context.selectedField.kind.replaceAll("_", " ")}</dd>
            </div>
            <div>
              <dt>Source status</dt>
              <dd>{context.selectedField.status}</dd>
            </div>
          </dl>
        </>
      )}
      {context.selected && (
        <>
          <hr />
          <p className="overline">Selected observation</p>
          <h2>{context.selected.source_index}</h2>
          <dl className="details">
            <div>
              <dt>Text field</dt>
              <dd>{fieldLabel || "None"}</dd>
            </div>
            {Object.entries(context.selected.metadata)
              .slice(0, 6)
              .map(([key, value]) => (
                <div key={key}>
                  <dt>{key.replaceAll("_", " ")}</dt>
                  <dd>{String(value ?? "—")}</dd>
                </div>
              ))}
          </dl>
          {context.textField && (
            <>
              <p className="overline spaced">Narrative</p>
              <p className="narrative">{context.selected.texts[context.textField]}</p>
            </>
          )}
        </>
      )}
      {context.figure && (
        <>
          <hr />
          <p className="overline">Dataset map</p>
          <dl className="details">
            <div>
              <dt>Projection</dt>
              <dd>{context.figure.provenance.projection_method.toUpperCase()}</dd>
            </div>
            <div>
              <dt>Map scope</dt>
              <dd>Full saved projection</dd>
            </div>
            <div>
              <dt>Observations</dt>
              <dd>{context.figure.provenance.observation_count}</dd>
            </div>
            <div>
              <dt>Saved source</dt>
              <dd className="mono">{context.figure.provenance.source_projection_id}</dd>
            </div>
          </dl>
        </>
      )}
    </>
  );
}
