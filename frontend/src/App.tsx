import { useEffect, useRef, useState, type DragEvent } from "react";
import type { DataSource } from "./services/dataSource";
import { DataSourceError, configuredDataSource } from "./services/dataSource";
import type {
  DatasetReview,
  FigureResponse,
  LanguagePreviewResponse,
  ObjectDetailResponse,
  Observation,
  ObservationQuery,
  WorkspaceBundle,
} from "./types/contracts";
import { ProjectBrowser } from "./components/ProjectBrowser";
import { ProjectLibrary } from "./components/ProjectLibrary";
import { WorkingDataWorkspace } from "./components/WorkingDataWorkspace";
import { FigureEditor } from "./components/FigureEditor";
import { Inspector, type InspectorContext } from "./components/Inspector";
import { DataReview } from "./components/DataReview";
import { MeasuresWorkspace } from "./components/MeasuresWorkspace";
import { LanguageWorkspace } from "./components/LanguageWorkspace";
import { ModelingWorkspace } from "./components/ModelingWorkspace";
import { StructureWorkspace } from "./components/StructureWorkspace";
import { SavedFigureEditor } from "./components/SavedFigureEditor";
import { ReportWorkspace } from "./components/ReportWorkspace";
import { ActivityCatalog } from "./components/ActivityCatalog";
import { ActivityFrame } from "./components/ActivityFrame";
import { VariablesInventory } from "./components/VariablesInventory";
import { ObjectViewer } from "./components/ObjectViewer";
import { StackWorkspace } from "./components/StackWorkspace";
import { DocumentationHub } from "./documentation/DocumentationHub";
import { DraftProvider, useDraftStore } from "./workspace/DraftStore";
import {
  emptyWorkingDataScope,
  type ActivityId,
  type AreaStacksState,
  type ResearchArea,
  type StackArea,
  type WorkingDataScope,
  type WorkspaceComposition,
  type WorkspaceLocation,
} from "./workspace/types";
import { activityById } from "./workspace/activityRegistry";
import {
  addPanel,
  emptyAreaStacks,
  locationKey,
  movePanel,
  movePanelToIndex,
  removePanel,
  renamePanel,
  togglePanel,
  togglePanelEnlarged,
  validAreaStacks,
} from "./workspace/composition";
import {
  areaDefinitions,
  areaForActivity,
  areaForLocation,
  areaForObject,
  locationForObject,
} from "./workspace/areas";
import {
  makePortableWorkspace,
  restoreAreaStacks,
  restoredDrafts,
  restoredEditors,
} from "./workspace/portable";
import { ThemeToggle } from "./theme";
import logoUrl from "./assets/NLPsych_logo.png";
import "./styles/tokens.css";
import "./styles/app.css";

type View = "table" | "map" | "split";
type InstallReason = "initial" | "acquisition" | "archive" | "refresh";
const defaultDataSource = configuredDataSource();
const INSTANCE_KEY = "nlpsych-focus-project-instance-v1";

function downloadBlob(name: string, blob: Blob) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = name;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 500);
}

function newWorkspaceId() {
  return (
    globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(36).slice(2)}`
  );
}

function Acquisition({
  source,
  replacing,
  busy,
  error,
  onCancel,
  onDataset,
  onArchive,
  onExample,
  onDocs,
}: {
  source: DataSource;
  replacing: boolean;
  busy: boolean;
  error: string;
  onCancel: () => void;
  onDataset: (file: File) => void;
  onArchive: (file: File) => void;
  onExample: () => void;
  onDocs: () => void;
}) {
  const datasetInput = useRef<HTMLInputElement>(null);
  const archiveInput = useRef<HTMLInputElement>(null);
  const disabled = busy || source.mode === "static";
  function receive(file: File, kind?: "dataset" | "archive") {
    if (disabled) return;
    const archive = kind === "archive" || (!kind && file.name.toLowerCase().endsWith(".nlpsych"));
    if (archive) onArchive(file);
    else onDataset(file);
  }
  function dropped(event: DragEvent, kind?: "dataset" | "archive") {
    event.preventDefault();
    event.stopPropagation();
    const file = event.dataTransfer.files?.[0];
    if (file) receive(file, kind);
  }
  return (
    <main
      className="acquisition-shell"
      onDragOver={(event) => event.preventDefault()}
      onDrop={(event) => dropped(event)}
    >
      <div className="acquisition-brand">
        <span className="brand-mark">
          <img src={logoUrl} alt="" />
        </span>
        <span>NLPsych</span>
        <div className="acquisition-actions">
          <button className="button small" onClick={onDocs}>
            Documentation
          </button>
          <ThemeToggle />
        </div>
      </div>
      <section className="acquisition-card" aria-labelledby="acquisition-title">
        <p className="eyebrow">Local scientific workspace</p>
        <h1 id="acquisition-title">
          {replacing ? "Switch the active project" : "Open or start a project"}
        </h1>
        <p>
          Everything runs on this computer. Start from a data file, reopen a saved project, or
          explore the example.
        </p>
        {error && (
          <div className="inline-note error" role="alert">
            {error}
          </div>
        )}
        <div className="acquisition-grid">
          <div
            className="acquisition-option file-drop-zone"
            onDragOver={(event) => event.preventDefault()}
            onDrop={(event) => dropped(event, "dataset")}
          >
            <strong>New project from file</strong>
            <span>CSV, TSV, or XLSX · click or drop one file here</span>
            <button
              type="button"
              className="button primary"
              disabled={disabled}
              onClick={() => datasetInput.current?.click()}
            >
              Choose dataset file
            </button>
            <input
              ref={datasetInput}
              className="sr-only"
              aria-label="New project dataset"
              type="file"
              accept=".csv,.tsv,.xlsx"
              disabled={disabled}
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) receive(file, "dataset");
                event.currentTarget.value = "";
              }}
            />
          </div>
          <div
            className="acquisition-option file-drop-zone"
            onDragOver={(event) => event.preventDefault()}
            onDrop={(event) => dropped(event, "archive")}
          >
            <strong>Open NLPsych project</strong>
            <span>Safe `.nlpsych` archive · click or drop one file here</span>
            <button
              type="button"
              className="button primary"
              disabled={disabled}
              onClick={() => archiveInput.current?.click()}
            >
              Choose project archive
            </button>
            <input
              ref={archiveInput}
              className="sr-only"
              aria-label="Open NLPsych project"
              type="file"
              accept=".nlpsych"
              disabled={disabled}
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) receive(file, "archive");
                event.currentTarget.value = "";
              }}
            />
          </div>
          <button className="acquisition-option" disabled={busy} onClick={onExample}>
            <strong>Load example project</strong>
            <span>A synthetic study with every analysis already run</span>
          </button>
        </div>
        {source.mode === "static" && (
          <div className="callout">
            This online demo can't open files or run analyses. Open the example project to explore
            the interface.
          </div>
        )}
        <div className="button-row">
          {replacing && (
            <button className="button" onClick={onCancel}>
              Return to active project
            </button>
          )}
          <span className="muted small">No external upload, account, database, or telemetry.</span>
        </div>
      </section>
    </main>
  );
}

function WorkspaceApp({ dataSource }: { dataSource: DataSource }) {
  const drafts = useDraftStore();
  const [bundle, setBundle] = useState<WorkspaceBundle | null>();
  const [figure, setFigure] = useState<FigureResponse | null>(null);
  const [error, setError] = useState("");
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);
  const [showAcquire, setShowAcquire] = useState(false);
  const [activeObject, setActiveObject] = useState("dataset:source");
  const [location, setLocation] = useState<WorkspaceLocation>({
    kind: "explore",
    objectId: "dataset:source",
  });
  const [projectInstanceId, setProjectInstanceId] = useState("");
  const [detail, setDetail] = useState<ObjectDetailResponse>();
  const [workspaceId, setWorkspaceId] = useState("");
  const [resumeObject, setResumeObject] = useState("");
  const [selectedId, setSelectedId] = useState("");
  const [textField, setTextField] = useState("");
  const [filter, setFilter] = useState("");
  const [view, setView] = useState<View>("split");
  const [scope, setScope] = useState<WorkingDataScope>(() => emptyWorkingDataScope());
  const [selectedFieldId, setSelectedFieldId] = useState("");
  const [selectedCache, setSelectedCache] = useState<Observation>();
  const [reviewOverview, setReviewOverview] = useState<DatasetReview | null>();
  const [reviewFocusRequest, setReviewFocusRequest] = useState(0);
  const [provisionalPreview, setProvisionalPreview] = useState<LanguagePreviewResponse>();
  const [provisionalState, setProvisionalState] = useState<
    "idle" | "working" | "ready" | "blocked"
  >("idle");
  const [provisionalError, setProvisionalError] = useState("");
  const [provisionalEnabled, setProvisionalEnabled] = useState(false);
  const [provisionalAttempt, setProvisionalAttempt] = useState(0);
  const [observationLoading, setObservationLoading] = useState(false);
  const [observationEpoch, setObservationEpoch] = useState(0);
  // Closed by default so the main column has room; selecting a row or point opens it.
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [browserOpen, setBrowserOpen] = useState(true);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [dismissedReminders, setDismissedReminders] = useState<string[]>([]);
  const [showDocumentation, setShowDocumentation] = useState(false);
  const [areaStacks, setAreaStacks] = useState<AreaStacksState>(() => emptyAreaStacks());
  const [details, setDetails] = useState<Record<string, ObjectDetailResponse>>({});
  const [contextSelection, setContextSelection] = useState<ObjectDetailResponse>();
  const projectInstanceRef = useRef("");
  const provisionalRequest = useRef(0);
  const observationRequest = useRef(0);
  const observationSelectionRequest = useRef(0);
  const observationPaging = useRef(false);

  function establishIdentity(loaded: WorkspaceBundle, reason: InstallReason) {
    if (reason === "refresh" && projectInstanceId && workspaceId)
      return { instanceId: projectInstanceId, portableId: workspaceId };
    if (loaded.project.workspace?.workspace_id) {
      const portableId = loaded.project.workspace.workspace_id;
      return { instanceId: `${loaded.project.id}:${portableId}`, portableId };
    }
    if (reason === "initial")
      try {
        const saved = JSON.parse(sessionStorage.getItem(INSTANCE_KEY) ?? "{}") as {
          projectId?: string;
          instanceId?: string;
          workspaceId?: string;
        };
        if (saved.projectId === loaded.project.id && saved.instanceId && saved.workspaceId)
          return { instanceId: saved.instanceId, portableId: saved.workspaceId };
      } catch {
        /* use a fresh namespace */
      }
    const portableId = newWorkspaceId();
    return { instanceId: `${loaded.project.id}:${portableId}`, portableId };
  }

  function install(loaded: WorkspaceBundle | null, reason: InstallReason = "refresh") {
    setBundle(loaded);
    setObservationEpoch((current) => current + 1);
    setFigure(loaded?.figure ?? null);
    setShowAcquire(false);
    setDetail(undefined);
    setDetails({});
    setContextSelection(undefined);
    if (!loaded) return;
    const identity = establishIdentity(loaded, reason);
    const instanceId = identity.instanceId;
    projectInstanceRef.current = instanceId;
    setProjectInstanceId(instanceId);
    setWorkspaceId(identity.portableId);
    sessionStorage.setItem(
      INSTANCE_KEY,
      JSON.stringify({
        projectId: loaded.project.id,
        instanceId,
        workspaceId: identity.portableId,
      }),
    );
    if (reason === "refresh") return;
    const key = `nlpsych-workspace:${identity.portableId}`;
    let saved: Partial<{
      activeObject: string;
      selectedId: string;
      textField: string;
      filter: string;
      view: View;
      inspectorOpen: boolean;
      browserOpen: boolean;
      scope: WorkingDataScope;
      selectedFieldId: string;
    }> = {};
    try {
      saved = JSON.parse(sessionStorage.getItem(key) ?? "{}");
    } catch {
      /* ignore invalid browser state */
    }
    const portable = loaded.project.workspace;
    const requestedObject = portable?.explorer.active_object ?? saved.activeObject;
    const requestedRow = portable?.explorer.selected_id ?? saved.selectedId;
    const requestedField = portable?.explorer.text_field ?? saved.textField;
    const objectId = loaded.project.objects.some((item) => item.id === requestedObject)
      ? requestedObject!
      : loaded.project.default_object_id;
    const rowId = loaded.observations.observations.some((item) => item.id === requestedRow)
      ? requestedRow!
      : (loaded.observations.observations[0]?.id ?? "");
    const fieldId = loaded.project.text_fields.some((item) => item.id === requestedField)
      ? requestedField!
      : (loaded.project.text_fields[0]?.id ?? "");
    provisionalRequest.current += 1;
    setProvisionalPreview(undefined);
    setProvisionalState("idle");
    setProvisionalError("");
    setProvisionalEnabled(reason === "acquisition" && !loaded.figure && Boolean(fieldId));
    setActiveObject(objectId);
    setLocation({ kind: "explore", objectId });
    setSelectedId(rowId);
    setTextField(fieldId);
    setSelectedCache(loaded.observations.observations.find((item) => item.id === rowId));
    setSelectedFieldId(
      saved.selectedFieldId &&
        loaded.project.objects.some((item) => item.id === saved.selectedFieldId)
        ? saved.selectedFieldId
        : fieldId
          ? `variable:${fieldId}`
          : "",
    );
    setFilter("");
    setView(portable?.explorer.view ?? saved.view ?? "split");
    setInspectorOpen(portable?.explorer.inspector_open ?? saved.inspectorOpen ?? false);
    setBrowserOpen(portable?.explorer.browser_open ?? saved.browserOpen ?? true);
    setScope({
      ...emptyWorkingDataScope(),
      sort_by: portable?.explorer.sort_by ?? saved.scope?.sort_by ?? "",
      sort_direction: portable?.explorer.sort_direction ?? saved.scope?.sort_direction ?? "asc",
    });
    if (portable)
      drafts.installPortable(instanceId, restoredDrafts(portable), restoredEditors(portable));
    try {
      setDismissedReminders(
        JSON.parse(sessionStorage.getItem(`nlpsych-dismissed-reminders:${instanceId}`) ?? "[]"),
      );
    } catch {
      setDismissedReminders([]);
    }
    try {
      const raw =
        sessionStorage.getItem(`nlpsych-area-stacks:${instanceId}`) ??
        sessionStorage.getItem(`nlpsych-stack:${instanceId}`) ??
        "{}";
      const restored = portable ? restoreAreaStacks(portable) : validAreaStacks(JSON.parse(raw));
      if (!portable)
        restored.stacks["working-data"] = addPanel(restored.stacks["working-data"], {
          kind: "explore",
          objectId,
        });
      setAreaStacks(restored);
      if (restored.activeArea !== "library") {
        const stack = restored.stacks[restored.activeArea];
        const active =
          stack.panels.find((panel) => panel.id === stack.activePanelId) ?? stack.panels[0];
        if (active) setLocation(active.location);
      }
    } catch {
      const restored = emptyAreaStacks();
      restored.stacks["working-data"] = addPanel(restored.stacks["working-data"], {
        kind: "explore",
        objectId,
      });
      setAreaStacks(restored);
    }
  }

  useEffect(() => {
    let active = true;
    dataSource
      .loadWorkspace()
      .then((loaded) => active && install(loaded, "initial"))
      .catch(
        (reason) => active && setError(reason instanceof Error ? reason.message : String(reason)),
      );
    return () => {
      active = false;
    };
  }, [dataSource]);
  useEffect(() => {
    if (!bundle || !workspaceId) return;
    const key = `nlpsych-workspace:${workspaceId}`;
    sessionStorage.setItem(
      key,
      JSON.stringify({
        activeObject,
        selectedId,
        textField,
        filter,
        view,
        inspectorOpen,
        browserOpen,
        scope,
        selectedFieldId,
      }),
    );
  }, [
    bundle,
    workspaceId,
    activeObject,
    selectedId,
    textField,
    filter,
    view,
    inspectorOpen,
    browserOpen,
    scope,
    selectedFieldId,
  ]);
  useEffect(() => {
    if (projectInstanceId)
      sessionStorage.setItem(
        `nlpsych-dismissed-reminders:${projectInstanceId}`,
        JSON.stringify(dismissedReminders),
      );
  }, [projectInstanceId, dismissedReminders]);
  useEffect(() => {
    if (projectInstanceId)
      sessionStorage.setItem(
        `nlpsych-area-stacks:${projectInstanceId}`,
        JSON.stringify(areaStacks),
      );
  }, [projectInstanceId, areaStacks]);
  useEffect(() => {
    if (!bundle || (areaStacks.activeArea !== "figures" && areaStacks.activeArea !== "reports"))
      return;
    const area = areaStacks.activeArea;
    if (areaStacks.stacks[area].panels.length) return;
    const target = {
      kind: "activity",
      activityId: area === "figures" ? "figures" : "report",
    } as WorkspaceLocation;
    setAreaStacks((current) =>
      current.stacks[area].panels.length
        ? current
        : {
            ...current,
            stacks: { ...current.stacks, [area]: addPanel(current.stacks[area], target) },
          },
    );
    setLocation(target);
  }, [
    areaStacks.activeArea,
    areaStacks.stacks.figures.panels.length,
    areaStacks.stacks.reports.panels.length,
    bundle,
  ]);
  useEffect(() => {
    if (!bundle) return;
    const available = new Set(
      bundle.project.objects.filter((item) => item.status !== "archived").map((item) => item.id),
    );
    const valid = (candidate: WorkspaceLocation) => {
      if (
        candidate.kind === "activity" ||
        candidate.kind === "catalog" ||
        candidate.kind === "variables"
      )
        return true;
      if (candidate.kind === "report" && candidate.objectId === null) return true;
      return (
        "objectId" in candidate && candidate.objectId !== null && available.has(candidate.objectId)
      );
    };
    setAreaStacks((current) => {
      let changed = false;
      const stacks = { ...current.stacks };
      for (const area of Object.keys(stacks) as StackArea[]) {
        const panels = stacks[area].panels.filter((panel) => valid(panel.location));
        if (panels.length === stacks[area].panels.length) continue;
        changed = true;
        const activePanelId = panels.some((panel) => panel.id === stacks[area].activePanelId)
          ? stacks[area].activePanelId
          : (panels[0]?.id ?? null);
        stacks[area] = { panels, activePanelId };
      }
      return changed ? { ...current, stacks } : current;
    });
    if (!valid(location)) {
      const fallback = {
        kind: "explore",
        objectId: bundle.project.default_object_id,
      } as WorkspaceLocation;
      setLocation(fallback);
      setActiveObject(bundle.project.default_object_id);
      setDetail(undefined);
      setContextSelection(undefined);
    }
    setDetails((current) =>
      Object.fromEntries(
        Object.entries(current).filter(([identifier]) => available.has(identifier)),
      ),
    );
  }, [bundle?.project.objects, bundle?.project.default_object_id, location]);
  useEffect(() => {
    if (!bundle || location.kind !== "savedObject") return;
    const controller = new AbortController();
    let active = true;
    const requestedId = location.objectId;
    const requestedInstance = projectInstanceRef.current;
    setDetail(undefined);
    dataSource
      .loadObject(requestedId)
      .then((loaded) => {
        if (
          active &&
          !controller.signal.aborted &&
          projectInstanceRef.current === requestedInstance &&
          loaded?.object.id === requestedId
        )
          setDetail(loaded);
      })
      .catch(
        (reason) =>
          active &&
          !controller.signal.aborted &&
          projectInstanceRef.current === requestedInstance &&
          setStatus(reason instanceof Error ? reason.message : String(reason)),
      );
    return () => {
      active = false;
      controller.abort();
    };
  }, [dataSource, bundle, location]);
  const stackSavedIds = Object.values(areaStacks.stacks)
    .flatMap((stack) => stack.panels)
    .filter((panel) => panel.location.kind === "savedObject")
    .map(
      (panel) => (panel.location as Extract<WorkspaceLocation, { kind: "savedObject" }>).objectId,
    )
    .sort()
    .join("|");
  useEffect(() => {
    if (!bundle || !stackSavedIds) return;
    let active = true;
    const instance = projectInstanceRef.current;
    for (const id of stackSavedIds.split("|").filter(Boolean))
      if (!details[id])
        dataSource
          .loadObject(id)
          .then((loaded) => {
            if (active && loaded?.object.id === id && instance === projectInstanceRef.current)
              setDetails((current) => ({ ...current, [id]: loaded }));
          })
          .catch(
            (reason) =>
              active && setStatus(reason instanceof Error ? reason.message : String(reason)),
          );
    return () => {
      active = false;
    };
  }, [dataSource, bundle, stackSavedIds, projectInstanceId]);
  useEffect(() => {
    if (!bundle) return;
    let active = true;
    dataSource
      .loadDatasetReview()
      .then((loaded) => {
        if (active) setReviewOverview(loaded);
      })
      .catch(() => {
        if (active) setReviewOverview(null);
      });
    return () => {
      active = false;
    };
  }, [dataSource, bundle?.project.id, bundle?.project.revision]);
  useEffect(() => {
    if (!bundle || dataSource.mode !== "local" || figure || !provisionalEnabled || !textField)
      return;
    const request = ++provisionalRequest.current;
    setProvisionalPreview(undefined);
    setProvisionalState("working");
    setProvisionalError("");
    dataSource
      .previewLanguage([textField], "sentence-transformers/all-MiniLM-L6-v2")
      .then((loaded) => {
        if (request !== provisionalRequest.current || !loaded) return;
        setProvisionalPreview(loaded);
        setProvisionalState(loaded.provisional_status === "ready" ? "ready" : "blocked");
      })
      .catch((reason) => {
        if (request !== provisionalRequest.current) return;
        setProvisionalState("blocked");
        setProvisionalError(reason instanceof Error ? reason.message : String(reason));
      });
  }, [
    bundle?.project.id,
    bundle?.project.data_hash,
    dataSource,
    figure,
    provisionalAttempt,
    provisionalEnabled,
    textField,
  ]);

  function observationQuery(offset = 0): ObservationQuery {
    return { offset, limit: 100, sort_by: scope.sort_by, sort_direction: scope.sort_direction };
  }
  useEffect(() => {
    if (!bundle || !projectInstanceId) return;
    const request = ++observationRequest.current;
    const timer = window.setTimeout(() => {
      setObservationLoading(true);
      dataSource
        .loadObservations(observationQuery())
        .then((loaded) => {
          if (request !== observationRequest.current) return;
          setBundle((current) => (current ? { ...current, observations: loaded } : current));
        })
        .catch(
          (reason) =>
            request === observationRequest.current &&
            setStatus(reason instanceof Error ? reason.message : String(reason)),
        )
        .finally(() => request === observationRequest.current && setObservationLoading(false));
    }, 180);
    return () => window.clearTimeout(timer);
  }, [dataSource, projectInstanceId, observationEpoch, scope.sort_by, scope.sort_direction]);
  async function refresh(focusObjectId?: string) {
    const loaded = await dataSource.loadWorkspace();
    if (!loaded) return;
    install(loaded, "refresh");
    if (!focusObjectId) return;
    const target = loaded.project.objects.find(
      (item) => item.id === focusObjectId && item.status !== "archived",
    );
    if (!target) return;
    const targetLocation = locationForObject(target);
    const targetArea = areaForObject(target);
    setActiveObject(target.id);
    setDetail(undefined);
    setContextSelection(undefined);
    setAreaStacks((current) => ({
      ...current,
      activeArea: targetArea,
      stacks: {
        ...current.stacks,
        [targetArea]: addPanel(current.stacks[targetArea], targetLocation),
      },
    }));
    setLocation(targetLocation);
  }
  async function selectWorkingProjection(projectionId: string) {
    setStatus("");
    try {
      await dataSource.selectProjection(projectionId);
      await refresh();
      setStatus("Working Data now shows the selected saved projection.");
    } catch (reason) {
      setStatus(reason instanceof Error ? reason.message : String(reason));
    }
  }
  async function createWorkingProjection(representationId: string) {
    setStatus("");
    try {
      const representation = bundle?.project.objects.find((item) => item.id === representationId);
      const result = await dataSource.runProjection({
        representation_id: representationId,
        name: `${representation?.name ?? "Representation"} · PCA map`,
        method: "pca",
        dimensions: 2,
        seed: 42,
        parameters: {},
        n_neighbors: 15,
        diagnostic_metric: "cosine",
        expected_revision: bundle!.project.revision,
      });
      if (!result) return;
      await refresh();
      setStatus("Saved PCA map created and shown in Working Data.");
    } catch (reason) {
      setStatus(reason instanceof Error ? reason.message : String(reason));
    }
  }
  async function acquire(
    operation: (force: boolean) => Promise<WorkspaceBundle>,
    installReason: "acquisition" | "archive" = "acquisition",
  ) {
    setBusy(true);
    setError("");
    try {
      install(await operation(false), installReason);
    } catch (reason) {
      if (
        reason instanceof DataSourceError &&
        reason.code === "unsaved_project" &&
        window.confirm(`${reason.message}\n\nReplace the active project without another export?`)
      )
        try {
          install(await operation(true), installReason);
        } catch (retry) {
          setError(retry instanceof Error ? retry.message : String(retry));
        }
      else setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy(false);
    }
  }
  async function exportProject() {
    const snapshot = makePortableWorkspace({
      workspaceId,
      areaStacks,
      activeObject,
      selectedId,
      textField,
      filter,
      view,
      inspectorOpen,
      browserOpen,
      scope,
      records: drafts.records[projectInstanceId] ?? {},
      editors: drafts.editorRecords[projectInstanceId],
    });
    setStatus("");
    try {
      const result = await dataSource.exportArchive(snapshot);
      if (!result) {
        setStatus("Saving a project file requires the local app.");
        return;
      }
      downloadBlob(result.filename, result.blob);
      setStatus(`Prepared ${result.filename} with this portable workspace snapshot.`);
      await refresh();
    } catch (reason) {
      setStatus(reason instanceof Error ? reason.message : String(reason));
    }
  }

  async function loadMoreObservations() {
    if (
      !bundle ||
      observationPaging.current ||
      observationLoading ||
      bundle.observations.observations.length >=
        (bundle.observations.filtered_total ?? bundle.observations.total)
    )
      return;
    observationPaging.current = true;
    setObservationLoading(true);
    try {
      const loaded = await dataSource.loadObservations(
        observationQuery(bundle.observations.observations.length),
      );
      setBundle((current) => {
        if (!current) return current;
        const seen = new Set<string>();
        const observations = [...current.observations.observations, ...loaded.observations].filter(
          (item) => !seen.has(item.id) && Boolean(seen.add(item.id)),
        );
        return { ...current, observations: { ...loaded, offset: 0, observations } };
      });
    } catch (reason) {
      setStatus(reason instanceof Error ? reason.message : String(reason));
    } finally {
      observationPaging.current = false;
      setObservationLoading(false);
    }
  }
  async function selectObservation(id: string) {
    setInspectorOpen(true);
    const request = ++observationSelectionRequest.current;
    const priorId = selectedId;
    setSelectedId(id);
    const item = bundle?.observations.observations.find((candidate) => candidate.id === id);
    if (item) {
      setSelectedCache(item);
      return;
    }
    if (!bundle) return;
    setObservationLoading(true);
    let rows = [...bundle.observations.observations];
    let response = bundle.observations;
    const total = bundle.observations.filtered_total ?? bundle.observations.total;
    try {
      while (rows.length < total && request === observationSelectionRequest.current) {
        response = await dataSource.loadObservations({
          ...observationQuery(rows.length),
          limit: 200,
        });
        if (!response.observations.length) break;
        const known = new Set(rows.map((candidate) => candidate.id));
        rows = [...rows, ...response.observations.filter((candidate) => !known.has(candidate.id))];
        const focused = rows.find((candidate) => candidate.id === id);
        if (focused) {
          setSelectedCache(focused);
          setBundle((current) =>
            current
              ? {
                  ...current,
                  observations: { ...response, offset: 0, limit: rows.length, observations: rows },
                }
              : current,
          );
          return;
        }
      }
      if (request === observationSelectionRequest.current) {
        setSelectedId(priorId);
        setStatus("That map point is outside the currently available table scope.");
      }
    } catch (reason) {
      if (request === observationSelectionRequest.current) {
        setSelectedId(priorId);
        setStatus(reason instanceof Error ? reason.message : String(reason));
      }
    } finally {
      if (request === observationSelectionRequest.current) setObservationLoading(false);
    }
  }
  function sortObservations(field: string) {
    setScope((current) => ({
      ...current,
      sort_by: field,
      sort_direction:
        current.sort_by === field && current.sort_direction === "asc" ? "desc" : "asc",
    }));
  }

  const documentation = showDocumentation && (
    <DocumentationHub dialog onClose={() => setShowDocumentation(false)} />
  );
  if (error && bundle === undefined)
    return (
      <>
        <main className="fatal">
          <h1>NLPsych web application could not load</h1>
          <p>{error}</p>
          <p>Start FastAPI for local mode, or use the static build.</p>
          <button className="button" onClick={() => setShowDocumentation(true)}>
            Open documentation
          </button>
        </main>
        {documentation}
      </>
    );
  if (bundle === undefined)
    return (
      <>
        <main className="loading" aria-busy="true">
          <div className="spinner" />
          <h1>Preparing project workspace</h1>
          <p>Checking the local project session…</p>
        </main>
        {documentation}
      </>
    );
  if (!bundle || showAcquire)
    return (
      <>
        <Acquisition
          source={dataSource}
          replacing={Boolean(bundle)}
          busy={busy}
          error={error}
          onCancel={() => {
            setShowAcquire(false);
            setError("");
          }}
          onDataset={(file) => void acquire((force) => dataSource.createFromDataset(file, force))}
          onArchive={(file) =>
            void acquire((force) => dataSource.openArchive(file, force), "archive")
          }
          onExample={() => void acquire((force) => dataSource.loadExample(force))}
          onDocs={() => setShowDocumentation(true)}
        />
        {documentation}
      </>
    );

  const observations = bundle.observations.observations;
  const selected =
    observations.find((item) => item.id === selectedId) ??
    (selectedCache?.id === selectedId ? selectedCache : undefined);
  const effectiveView: View = figure ? view : "table";
  const currentDrafts = Object.values(drafts.records[projectInstanceId] ?? {}).filter(
    (item) => item && item.status !== "pristine",
  );
  const reminderKey = (draft: (typeof currentDrafts)[number]) =>
    draft ? `activity:${draft.activityId}:${draft.status}:${draft.updatedAt}` : "";
  // The read-only demo cannot run anything, so it never offers to continue a draft.
  const reminderDrafts =
    dataSource.mode === "static"
      ? []
      : currentDrafts.filter((draft) => draft && !dismissedReminders.includes(reminderKey(draft)));
  const activeArea = areaStacks.activeArea;
  const currentStack = activeArea === "library" ? null : areaStacks.stacks[activeArea];
  function updateStack(
    area: StackArea,
    update: (stack: WorkspaceComposition) => WorkspaceComposition,
  ) {
    setAreaStacks((current) => ({
      ...current,
      stacks: { ...current.stacks, [area]: update(current.stacks[area]) },
    }));
  }
  function defaultLocation(area: StackArea): WorkspaceLocation | undefined {
    if (area === "working-data")
      return { kind: "explore", objectId: bundle!.project.default_object_id };
    const activity = (
      {
        language: "language",
        structure: "structure",
        measures: "measures",
        modeling: "modeling",
        figures: "figures",
        reports: "report",
      } as const
    )[area];
    if (area === "figures" || area === "reports") return { kind: "activity", activityId: activity };
    const availability = activityById(activity).availability(bundle!.project, dataSource.mode);
    if (availability.enabled) return { kind: "activity", activityId: activity };
    const object = bundle!.project.objects.find(
      (item) =>
        areaForObject(item) === area &&
        !["variable", "derived_variable", "text_field"].includes(item.kind),
    );
    return object ? locationForObject(object) : undefined;
  }
  function switchArea(area: ResearchArea) {
    setMobileOpen(false);
    setContextSelection(undefined);
    setAreaStacks((current) => ({ ...current, activeArea: area }));
    if (area === "library") return;
    const stack = areaStacks.stacks[area];
    const panel = stack.panels.find((item) => item.id === stack.activePanelId) ?? stack.panels[0];
    if (panel) {
      setLocation(panel.location);
      return;
    }
    const initial = defaultLocation(area);
    if (initial) {
      updateStack(area, (current) => addPanel(current, initial));
      setLocation(initial);
    }
  }
  function navigate(targetLocation: WorkspaceLocation, explicitArea?: StackArea) {
    const area =
      explicitArea ??
      areaForLocation(
        targetLocation,
        bundle!.project.objects,
        activeArea === "library" ? "working-data" : activeArea,
      );
    setAreaStacks((current) => ({
      ...current,
      activeArea: area,
      stacks: { ...current.stacks, [area]: addPanel(current.stacks[area], targetLocation) },
    }));
    setLocation(targetLocation);
    setMobileOpen(false);
  }
  function openCatalog() {
    navigate({ kind: "catalog" }, activeArea === "library" ? "working-data" : activeArea);
  }
  function openObject(id: string) {
    const target = bundle!.project.objects.find((item) => item.id === id);
    if (!target) return;
    if (target.status === "archived") {
      setStatus("Restore this archived object in Project Library before opening it in a Stack.");
      return;
    }
    if (
      location.kind === "figure" &&
      id !== activeObject &&
      drafts.editorRecords[projectInstanceId]?.figures[activeObject]?.dirty
    ) {
      setResumeObject(activeObject);
      sessionStorage.setItem(`nlpsych-draft:${projectInstanceId}`, activeObject);
    }
    setActiveObject(id);
    setMobileOpen(false);
    setDetail(undefined);
    setContextSelection(undefined);
    if (target?.kind === "text_field") setTextField(target.name);
    navigate(locationForObject(target), areaForObject(target));
  }
  function selectContextObject(id: string) {
    const requestedInstance = projectInstanceRef.current;
    dataSource
      .loadObject(id)
      .then((loaded) => {
        if (loaded?.object.id === id && projectInstanceRef.current === requestedInstance)
          setContextSelection(loaded);
      })
      .catch((reason) => setStatus(reason instanceof Error ? reason.message : String(reason)));
  }
  function openActivity(activityId: ActivityId) {
    const target = { kind: "activity", activityId } as WorkspaceLocation;
    const area = areaForActivity(activityId);
    setAreaStacks((current) => {
      const stacks = Object.fromEntries(
        Object.entries(current.stacks).map(([key, stack]) => [key, removePanel(stack, "catalog")]),
      ) as AreaStacksState["stacks"];
      return { activeArea: area, stacks: { ...stacks, [area]: addPanel(stacks[area], target) } };
    });
    setLocation(target);
    setMobileOpen(false);
    setContextSelection(undefined);
  }
  function openDataReview() {
    navigate({ kind: "activity", activityId: "data-review" }, "working-data");
    setReviewFocusRequest((current) => current + 1);
  }
  function finishDataReview(representationId?: string) {
    const workingLocation = {
      kind: "explore",
      objectId: bundle!.project.default_object_id,
    } as WorkspaceLocation;
    const workingPanelId = locationKey(workingLocation);
    const reviewPanelId = locationKey({ kind: "activity", activityId: "data-review" });
    setAreaStacks((current) => {
      const opened = addPanel(current.stacks["working-data"], workingLocation);
      const stack = {
        ...opened,
        activePanelId: workingPanelId,
        panels: opened.panels.map((panel) =>
          panel.id === reviewPanelId
            ? { ...panel, collapsed: true, enlarged: false }
            : panel.id === workingPanelId
              ? { ...panel, collapsed: false, enlarged: false }
              : panel,
        ),
      };
      return {
        ...current,
        activeArea: "working-data",
        stacks: { ...current.stacks, "working-data": stack },
      };
    });
    setLocation(workingLocation);
    setActiveObject(bundle!.project.default_object_id);
    setContextSelection(undefined);
    setStatus(
      representationId
        ? "Dataset review complete. The first reusable text representation was saved."
        : "Dataset review complete. Returned to Working Data without saving a representation.",
    );
  }
  function compareRepresentation(id: string) {
    sessionStorage.setItem(`nlpsych-language-compare-seed:${projectInstanceId}`, id);
    openActivity("language");
  }
  function openStructureFrom(id: string, mode?: "compare" | "stability") {
    sessionStorage.setItem(
      `nlpsych-structure-seed:${projectInstanceId}`,
      JSON.stringify({ id, mode }),
    );
    openActivity("structure");
  }
  function addToReport(id: string) {
    sessionStorage.setItem(`nlpsych-report-seed:${projectInstanceId}`, id);
    openActivity("report");
  }
  function openSavedResult(id: string) {
    openObject(id);
  }

  const explorer = (
    <WorkingDataWorkspace
      source={dataSource}
      project={bundle.project}
      observations={bundle.observations}
      figure={figure}
      provisionalPreview={provisionalPreview}
      provisionalState={provisionalState}
      provisionalError={provisionalError}
      review={reviewOverview}
      selected={selected}
      selectedId={selectedId}
      textField={textField}
      view={view}
      scope={scope}
      loading={observationLoading}
      staticMode={dataSource.mode === "static"}
      onSelect={selectObservation}
      onTextField={setTextField}
      onView={setView}
      onSort={sortObservations}
      onLoadMore={() => void loadMoreObservations()}
      onReview={openDataReview}
      onPreparePreview={() => {
        setProvisionalEnabled(true);
        setProvisionalAttempt((current) => current + 1);
      }}
      onConfigureLanguage={() => openActivity("language")}
      onSelectProjection={selectWorkingProjection}
      onCreateProjection={createWorkingProjection}
      onOpenFigure={() => figure && openObject(figure.id)}
      onQuickPlotSaved={(figureId) => refresh(figureId)}
    />
  );

  function renderLocation(targetLocation: WorkspaceLocation) {
    const targetDraft =
      targetLocation.kind === "activity"
        ? drafts.records[projectInstanceId]?.[targetLocation.activityId]
        : undefined;
    if (targetLocation.kind === "catalog")
      return (
        <ActivityCatalog
          project={bundle!.project}
          mode={dataSource.mode}
          drafts={drafts.records[projectInstanceId]}
          onOpen={openActivity}
          onClose={() => {
            const area = activeArea === "library" ? "working-data" : activeArea;
            updateStack(area, (current) => removePanel(current, locationKey(targetLocation)));
          }}
        />
      );
    if (targetLocation.kind === "variables")
      return <VariablesInventory objects={bundle!.project.objects} onOpen={openObject} />;
    if (targetLocation.kind === "activity")
      return (
        <ActivityFrame
          activityId={targetLocation.activityId}
          status={targetDraft?.status}
          savedResultId={targetDraft?.savedResultId}
          onDiscard={
            targetDraft
              ? () => drafts.discard(projectInstanceId, targetLocation.activityId)
              : undefined
          }
          onOpenResult={openSavedResult}
        >
          {targetLocation.activityId === "data-review" && (
            <DataReview
              source={dataSource}
              focusRequest={reviewFocusRequest}
              preview={provisionalPreview}
              provisionalState={provisionalState}
              provisionalError={provisionalError}
              textField={textField}
              onPreparePreview={() => {
                setProvisionalEnabled(true);
                setProvisionalAttempt((current) => current + 1);
              }}
              onChanged={refresh}
              onFinished={finishDataReview}
            />
          )}
          {targetLocation.activityId === "measures" && (
            <MeasuresWorkspace
              source={dataSource}
              projectInstanceId={projectInstanceId}
              onChanged={refresh}
              onCompleted={openSavedResult}
            />
          )}
          {targetLocation.activityId === "language" && (
            <LanguageWorkspace
              source={dataSource}
              project={bundle!.project}
              projectInstanceId={projectInstanceId}
              onChanged={refresh}
              onOpenResult={openSavedResult}
            />
          )}
          {targetLocation.activityId === "structure" && (
            <StructureWorkspace
              source={dataSource}
              project={bundle!.project}
              projectInstanceId={projectInstanceId}
              onChanged={refresh}
              onOpenResult={openSavedResult}
            />
          )}
          {targetLocation.activityId === "modeling" && (
            <ModelingWorkspace
              source={dataSource}
              project={bundle!.project}
              projectInstanceId={projectInstanceId}
              onChanged={refresh}
              onOpenResult={openSavedResult}
            />
          )}
          {targetLocation.activityId === "figures" && (
            <SavedFigureEditor
              key={`${projectInstanceId}:figures:activity`}
              source={dataSource}
              objectId=""
              project={bundle!.project}
              onChanged={refresh}
              portableDraft={drafts.editorRecords[projectInstanceId]?.figures.activity}
              onPortableDraft={(draft) =>
                drafts.writeEditor(projectInstanceId, "figures", "activity", draft)
              }
            />
          )}
          {targetLocation.activityId === "report" && (
            <ReportWorkspace
              key={`${projectInstanceId}:reports:activity`}
              source={dataSource}
              project={bundle!.project}
              storageNamespace={projectInstanceId}
              onChanged={refresh}
              onExportProject={exportProject}
              portableDraft={drafts.editorRecords[projectInstanceId]?.reports.activity}
              onPortableDraft={(draft) =>
                drafts.writeEditor(projectInstanceId, "reports", "activity", draft)
              }
            />
          )}
        </ActivityFrame>
      );
    if (targetLocation.kind === "figure")
      return targetLocation.objectId === figure?.id && figure ? (
        <FigureEditor
          source={dataSource}
          bundle={bundle!}
          figure={figure}
          observations={observations}
          selectedId={selectedId}
          onSelect={selectObservation}
          onFigure={setFigure}
        />
      ) : (
        <SavedFigureEditor
          key={`${projectInstanceId}:figures:${targetLocation.objectId}`}
          source={dataSource}
          objectId={targetLocation.objectId}
          project={bundle!.project}
          onChanged={refresh}
          portableDraft={drafts.editorRecords[projectInstanceId]?.figures[targetLocation.objectId]}
          onPortableDraft={(draft) =>
            drafts.writeEditor(projectInstanceId, "figures", targetLocation.objectId, draft)
          }
        />
      );
    if (targetLocation.kind === "report") {
      const key = targetLocation.objectId ?? "new";
      return (
        <ReportWorkspace
          key={`${projectInstanceId}:reports:${key}`}
          source={dataSource}
          project={bundle!.project}
          storageNamespace={projectInstanceId}
          reportId={targetLocation.objectId ?? undefined}
          onChanged={refresh}
          onExportProject={exportProject}
          portableDraft={drafts.editorRecords[projectInstanceId]?.reports[key]}
          onPortableDraft={(draft) => drafts.writeEditor(projectInstanceId, "reports", key, draft)}
        />
      );
    }
    if (targetLocation.kind === "savedObject")
      return (
        <ObjectViewer
          detail={
            details[targetLocation.objectId] ??
            (location.kind === "savedObject" && location.objectId === targetLocation.objectId
              ? detail
              : undefined)
          }
          source={dataSource}
          project={bundle!.project}
          onChanged={refresh}
          onOpenObject={openObject}
          onSelectContext={selectContextObject}
          onCompareRepresentation={compareRepresentation}
          onOpenStructure={openStructureFrom}
          onAddToReport={addToReport}
        />
      );
    return explorer;
  }
  const activePanel = currentStack?.panels.find((panel) => panel.id === currentStack.activePanelId);
  const activeLocation =
    activeArea === "library"
      ? ({ kind: "catalog" } as WorkspaceLocation)
      : (activePanel?.location ?? location);
  const contextObjectId = "objectId" in activeLocation ? activeLocation.objectId : undefined;
  const contextObject = bundle.project.objects.find((item) => item.id === contextObjectId);
  const contextDraft =
    activeLocation.kind === "activity"
      ? drafts.records[projectInstanceId]?.[activeLocation.activityId]
      : undefined;
  let inspectorContext: InspectorContext;
  if (activeLocation.kind === "savedObject")
    inspectorContext = {
      kind: "saved",
      detail:
        contextSelection ??
        details[activeLocation.objectId] ??
        (location.kind === "savedObject" && location.objectId === activeLocation.objectId
          ? detail
          : undefined),
      activeObject: contextSelection?.object ?? contextObject,
    };
  else if (activeLocation.kind === "activity")
    inspectorContext = {
      kind: "activity",
      activityId: activeLocation.activityId,
      status: contextDraft?.status,
    };
  else if (activeLocation.kind === "figure" || activeLocation.kind === "report")
    inspectorContext = { kind: "figure", activeObject: contextObject };
  else if (activeArea === "library")
    inspectorContext = { kind: "collection", label: "Project Library" };
  else if (activeLocation.kind === "catalog" || activeLocation.kind === "variables")
    inspectorContext = {
      kind: "collection",
      label: activeLocation.kind === "catalog" ? "New analysis" : "Variables",
    };
  else
    inspectorContext = {
      kind: "dataset",
      activeObject: contextObject,
      selected,
      textField,
      textFields: bundle.project.text_fields,
      view: effectiveView,
      figure,
      effectiveN: bundle.observations.filtered_total ?? bundle.observations.total,
      distinctParticipants: bundle.observations.distinct_participants,
    };
  const areaLabel = areaDefinitions.find((area) => area.id === activeArea)?.label ?? "Workspace";
  const stackObjects =
    activeArea === "library"
      ? []
      : bundle.project.objects.filter((object) => areaForObject(object) === activeArea);

  return (
    <div className="app-shell">
      <a className="skip-link" href="#workspace">
        Skip to workspace
      </a>
      <header className="topbar">
        <button
          className="icon-button mobile-menu"
          onClick={() => setMobileOpen((open) => !open)}
          aria-label="Toggle project browser"
        >
          ☰
        </button>
        <button
          className="icon-button browser-toggle"
          onClick={() => setBrowserOpen((open) => !open)}
          aria-label={browserOpen ? "Hide research sidebar" : "Show research sidebar"}
          title={browserOpen ? "Hide research sidebar" : "Show research sidebar"}
          aria-expanded={browserOpen}
        >
          <span aria-hidden="true">{browserOpen ? "‹" : "›"}</span>
        </button>
        <div className="logo" aria-hidden="true">
          <img src={logoUrl} alt="" />
        </div>
        <div className="brand">NLPsych</div>
        <span className="top-divider" />
        <div className="project-name">{bundle.project.name}</div>
        <div className="top-actions">
          <button
            className="button primary new-analysis-button"
            aria-label="New analysis"
            onClick={openCatalog}
          >
            <span aria-hidden="true">＋</span>
            <span>New analysis</span>
          </button>
          <span className={`mode-pill ${dataSource.mode}`}>
            <i />
            {dataSource.mode === "local" ? "Local" : "Read-only demo"}
          </span>
          <button
            className="button small compact-action"
            aria-label="Open documentation"
            onClick={() => setShowDocumentation(true)}
          >
            <span aria-hidden="true" className="compact-action-icon">
              ?
            </span>
            <span className="compact-action-label">Docs</span>
          </button>
          <ThemeToggle />
          <button
            className="button small compact-action"
            aria-label="Export project"
            onClick={() => void exportProject()}
            disabled={dataSource.mode === "static"}
          >
            <span aria-hidden="true" className="compact-action-icon">
              ⇩
            </span>
            <span className="compact-action-label">Export project</span>
          </button>
          <button
            className="button small compact-action"
            aria-label="Switch project"
            onClick={() => setShowAcquire(true)}
          >
            <span aria-hidden="true" className="compact-action-icon">
              ⇄
            </span>
            <span className="compact-action-label">Switch project</span>
          </button>
        </div>
      </header>
      <div className="truth-banner">
        <strong>{dataSource.mode === "local" ? "Alpha" : "Online demo"}</strong>
        <span>
          {dataSource.mode === "local"
            ? `${bundle.project.source_label}. Your data stay on this computer.`
            : "Synthetic example only. Nothing is uploaded or computed."}
        </span>
      </div>
      {(reminderDrafts.length > 0 ||
        (resumeObject &&
          activeObject !== resumeObject &&
          !dismissedReminders.includes(`figure:${resumeObject}`))) && (
        <div className="resume-banner">
          <strong>Continue draft</strong>
          {reminderDrafts.map(
            (draft) =>
              draft && (
                <span className="resume-item" key={draft.activityId}>
                  <button className="button small" onClick={() => openActivity(draft.activityId)}>
                    {activityById(draft.activityId).title} · {draft.status}
                  </button>
                  <button
                    className="dismiss-reminder"
                    aria-label={`Dismiss ${activityById(draft.activityId).title} draft reminder`}
                    title="Dismiss reminder; draft remains available"
                    onClick={() =>
                      setDismissedReminders((current) => [...current, reminderKey(draft)])
                    }
                  >
                    ×
                  </button>
                </span>
              ),
          )}
          {resumeObject &&
            activeObject !== resumeObject &&
            !dismissedReminders.includes(`figure:${resumeObject}`) && (
              <span className="resume-item">
                <button className="button small" onClick={() => openObject(resumeObject)}>
                  Figure draft
                </button>
                <button
                  className="dismiss-reminder"
                  aria-label="Dismiss figure draft reminder"
                  title="Dismiss reminder; figure remains available"
                  onClick={() =>
                    setDismissedReminders((current) => [...current, `figure:${resumeObject}`])
                  }
                >
                  ×
                </button>
              </span>
            )}
        </div>
      )}
      {status && (
        <div className="status global-status" role="status">
          {status}
        </div>
      )}
      <div
        className={`page-grid ${inspectorOpen ? "" : "inspector-closed"} ${browserOpen ? "" : "browser-closed"}`}
      >
        <ProjectBrowser
          objects={bundle.project.objects}
          activeArea={activeArea}
          stacks={areaStacks.stacks}
          onArea={switchArea}
          onPanel={(area, id) => {
            const panel = areaStacks.stacks[area].panels.find((item) => item.id === id);
            if (!panel) return;
            setContextSelection(undefined);
            setAreaStacks((current) => ({
              ...current,
              activeArea: area,
              stacks: { ...current.stacks, [area]: { ...current.stacks[area], activePanelId: id } },
            }));
            setLocation(panel.location);
            if ("objectId" in panel.location && panel.location.objectId)
              setActiveObject(panel.location.objectId);
            setMobileOpen(false);
          }}
          onNewAnalysis={openCatalog}
          mobileOpen={mobileOpen}
        />
        <main id="workspace" className="workspace">
          {activeArea === "library" ? (
            <ProjectLibrary
              objects={bundle.project.objects}
              source={dataSource}
              revision={bundle.project.revision}
              onOpen={openObject}
              onChanged={refresh}
            />
          ) : (
            currentStack && (
              <StackWorkspace
                area={activeArea}
                areaLabel={areaLabel}
                panels={currentStack.panels}
                activePanelId={currentStack.activePanelId}
                objects={stackObjects}
                staticMode={dataSource.mode === "static"}
                draftStatuses={Object.fromEntries(
                  Object.entries(drafts.records[projectInstanceId] ?? {}).map(([id, record]) => [
                    id,
                    record?.status,
                  ]),
                )}
                renderLocation={renderLocation}
                onAdd={(target) => navigate(target)}
                onActivate={(id) => {
                  const panel = currentStack.panels.find((item) => item.id === id);
                  setContextSelection(undefined);
                  updateStack(activeArea, (current) => ({ ...current, activePanelId: id }));
                  if (panel) {
                    setLocation(panel.location);
                    if ("objectId" in panel.location && panel.location.objectId)
                      setActiveObject(panel.location.objectId);
                  }
                }}
                onCollapse={(id) => updateStack(activeArea, (current) => togglePanel(current, id))}
                onEnlarge={(id) =>
                  updateStack(activeArea, (current) => togglePanelEnlarged(current, id))
                }
                onRename={(id, title) =>
                  updateStack(activeArea, (current) => renamePanel(current, id, title))
                }
                onMove={(id, direction) =>
                  updateStack(activeArea, (current) => movePanel(current, id, direction))
                }
                onMoveTo={(id, index) =>
                  updateStack(activeArea, (current) => movePanelToIndex(current, id, index))
                }
                onRemove={(id) => updateStack(activeArea, (current) => removePanel(current, id))}
              />
            )
          )}
        </main>
        <button
          className="inspector-edge-toggle"
          aria-label={inspectorOpen ? "Hide context inspector" : "Show context inspector"}
          title={inspectorOpen ? "Hide context inspector" : "Show context inspector"}
          aria-expanded={inspectorOpen}
          aria-controls="context-inspector"
          onClick={() => setInspectorOpen((open) => !open)}
        >
          <span aria-hidden="true">{inspectorOpen ? "›" : "‹"}</span>
        </button>
        {inspectorOpen && <Inspector context={inspectorContext} onOpenObject={openObject} />}
      </div>
      {documentation}
    </div>
  );
}

export default function App({ dataSource = defaultDataSource }: { dataSource?: DataSource }) {
  return (
    <DraftProvider>
      <WorkspaceApp dataSource={dataSource} />
    </DraftProvider>
  );
}
