import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import type { ActivityId, DraftStatus, FigureEditorDraft, ReportEditorDraft } from "./types";

const STORAGE_KEY = "nlpsych-focus-drafts-v1";
const EDITOR_STORAGE_KEY = "nlpsych-editor-drafts-v1";

export interface DraftRecord<T = unknown> {
  activityId: ActivityId;
  projectInstanceId: string;
  status: DraftStatus;
  values: T;
  updatedAt: string;
  savedResultId?: string;
}

export type Records = Record<string, Partial<Record<ActivityId, DraftRecord>>>;
export interface EditorRecords {
  reports: Record<string, ReportEditorDraft>;
  figures: Record<string, FigureEditorDraft>;
}

interface DraftContextValue {
  records: Records;
  editorRecords: Record<string, EditorRecords>;
  write: <T>(
    projectId: string,
    activityId: ActivityId,
    values: T,
    status?: DraftStatus,
    savedResultId?: string,
  ) => void;
  discard: (projectId: string, activityId: ActivityId) => void;
  writeEditor: (
    projectId: string,
    kind: keyof EditorRecords,
    key: string,
    value: ReportEditorDraft | FigureEditorDraft,
  ) => void;
  installPortable: (
    projectId: string,
    records: Partial<Record<ActivityId, Omit<DraftRecord, "activityId" | "projectInstanceId">>>,
    editors?: Partial<EditorRecords>,
  ) => void;
}

const DraftContext = createContext<DraftContextValue | null>(null);

function restore(): Records {
  try {
    const value = JSON.parse(sessionStorage.getItem(STORAGE_KEY) ?? "{}");
    return value && typeof value === "object" ? (value as Records) : {};
  } catch {
    return {};
  }
}

function restoreEditors(): Record<string, EditorRecords> {
  try {
    const value = JSON.parse(sessionStorage.getItem(EDITOR_STORAGE_KEY) ?? "{}");
    return value && typeof value === "object" ? (value as Record<string, EditorRecords>) : {};
  } catch {
    return {};
  }
}

export function DraftProvider({ children }: { children: ReactNode }) {
  const [records, setRecords] = useState<Records>(restore);
  const [editorRecords, setEditorRecords] = useState<Record<string, EditorRecords>>(restoreEditors);
  useEffect(() => {
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify(records));
  }, [records]);
  useEffect(() => {
    sessionStorage.setItem(EDITOR_STORAGE_KEY, JSON.stringify(editorRecords));
  }, [editorRecords]);
  const value = useMemo<DraftContextValue>(
    () => ({
      records,
      editorRecords,
      write(projectId, activityId, values, status = "modified", savedResultId) {
        setRecords((current) => ({
          ...current,
          [projectId]: {
            ...current[projectId],
            [activityId]: {
              activityId,
              projectInstanceId: projectId,
              status,
              values,
              updatedAt: new Date().toISOString(),
              ...(savedResultId ? { savedResultId } : {}),
            },
          },
        }));
      },
      discard(projectId, activityId) {
        setRecords((current) => {
          const project = { ...(current[projectId] ?? {}) };
          delete project[activityId];
          return { ...current, [projectId]: project };
        });
      },
      writeEditor(projectId, kind, key, editor) {
        setEditorRecords((current) => {
          const project = current[projectId] ?? { reports: {}, figures: {} };
          return {
            ...current,
            [projectId]: {
              ...project,
              [kind]: { ...project[kind], [key]: editor },
            } as EditorRecords,
          };
        });
      },
      installPortable(projectId, imported, editors = {}) {
        const normalized = Object.fromEntries(
          Object.entries(imported).map(([activityId, record]) => [
            activityId,
            record
              ? {
                  ...record,
                  activityId,
                  projectInstanceId: projectId,
                  status: record.status === "running" ? "modified" : record.status,
                }
              : record,
          ]),
        ) as Partial<Record<ActivityId, DraftRecord>>;
        setRecords((current) => ({ ...current, [projectId]: normalized }));
        setEditorRecords((current) => ({
          ...current,
          [projectId]: {
            reports: editors.reports ?? {},
            figures: editors.figures ?? {},
          },
        }));
      },
    }),
    [records, editorRecords],
  );
  return <DraftContext.Provider value={value}>{children}</DraftContext.Provider>;
}

export function useDraftStore() {
  const value = useContext(DraftContext);
  if (!value) throw new Error("useDraftStore must be used inside DraftProvider");
  return value;
}

export function useActivityDraft<T>(projectId: string, activityId: ActivityId, defaults: T) {
  const store = useDraftStore();
  const record = store.records[projectId]?.[activityId] as DraftRecord<T> | undefined;
  const values = record?.values ?? defaults;
  return {
    values,
    status: record?.status ?? ("pristine" as DraftStatus),
    savedResultId: record?.savedResultId,
    update(change: Partial<T>) {
      store.write(
        projectId,
        activityId,
        { ...values, ...change },
        "modified",
        record?.savedResultId,
      );
    },
    replace(next: T, status: DraftStatus = "modified") {
      store.write(projectId, activityId, next, status, record?.savedResultId);
    },
    /** Fill in defaults (e.g. the first available source) without marking the draft modified. */
    prefill(change: Partial<T>) {
      store.write(
        projectId,
        activityId,
        { ...values, ...change },
        record?.status ?? "pristine",
        record?.savedResultId,
      );
    },
    mark(status: DraftStatus, savedResultId?: string) {
      store.write(projectId, activityId, values, status, savedResultId ?? record?.savedResultId);
    },
    discard() {
      store.discard(projectId, activityId);
    },
  };
}
