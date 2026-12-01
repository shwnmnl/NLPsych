// Long-running work (embeddings, topic fits, model experiments) outlives the panel that started
// it. The busy step lives here instead of in component state, so leaving and returning shows the
// job still running, the same job cannot start twice, and the header can say when it finished.
import {
  createContext,
  useCallback,
  useContext,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import type { ActivityId } from "./types";

export interface RunningJob {
  scope: string;
  step: string;
  /** Present only for steps worth showing in the header; quick checks stay silent. */
  label?: string;
  activityId: ActivityId;
  startedAt: number;
}

export interface FinishedJob {
  id: number;
  label: string;
  activityId: ActivityId;
  projectInstanceId: string;
  startedAt: number;
  finishedAt: number;
}

interface JobContextValue {
  running: Record<string, RunningJob>;
  finished: FinishedJob[];
  setStep: (
    scope: string,
    step: string,
    meta: { activityId: ActivityId; projectInstanceId: string; label?: string },
  ) => void;
  dismiss: (id: number) => void;
}

const JobContext = createContext<JobContextValue | null>(null);

export function JobProvider({ children }: { children: ReactNode }) {
  const [running, setRunning] = useState<Record<string, RunningJob>>({});
  const [finished, setFinished] = useState<FinishedJob[]>([]);
  const runningRef = useRef(running);
  runningRef.current = running;
  const nextId = useRef(1);
  const setStep = useCallback<JobContextValue["setStep"]>((scope, step, meta) => {
    const previous = runningRef.current[scope];
    if (step) {
      const job = {
        scope,
        step,
        // A follow-up step (loading the saved result) still belongs to the labelled job.
        label: meta.label ?? previous?.label,
        activityId: meta.activityId,
        // A job that moves to its next step keeps its start time.
        startedAt: previous ? previous.startedAt : Date.now(),
      };
      runningRef.current = { ...runningRef.current, [scope]: job };
      setRunning(runningRef.current);
      return;
    }
    if (!previous) return;
    const rest = { ...runningRef.current };
    delete rest[scope];
    runningRef.current = rest;
    setRunning(rest);
    if (previous.label) {
      const done: FinishedJob = {
        id: nextId.current++,
        label: previous.label,
        activityId: previous.activityId,
        projectInstanceId: meta.projectInstanceId,
        startedAt: previous.startedAt,
        finishedAt: Date.now(),
      };
      setFinished((current) => [done, ...current].slice(0, 4));
    }
  }, []);
  const dismiss = useCallback(
    (id: number) => setFinished((current) => current.filter((job) => job.id !== id)),
    [],
  );
  const value = useMemo(
    () => ({ running, finished, setStep, dismiss }),
    [running, finished, setStep, dismiss],
  );
  return <JobContext.Provider value={value}>{children}</JobContext.Provider>;
}

export function useJobs() {
  const value = useContext(JobContext);
  if (!value) throw new Error("useJobs must be used inside JobProvider");
  return value;
}

/**
 * A drop-in replacement for `useState("")` busy flags. `labels` names the steps that are real
 * jobs (shown in the header while running and announced when they end).
 */
export function useJobStep(
  projectInstanceId: string,
  activityId: ActivityId,
  labels: Record<string, string> = {},
): [string, (step: string) => void] {
  const jobs = useContext(JobContext);
  // Without a provider (isolated component tests) the step is plain local state.
  const [local, setLocal] = useState("");
  const scope = `${projectInstanceId}:${activityId}`;
  const labelsRef = useRef(labels);
  labelsRef.current = labels;
  const setStep = jobs?.setStep;
  const update = useCallback(
    (step: string) =>
      setStep
        ? setStep(scope, step, {
            activityId,
            projectInstanceId,
            label: labelsRef.current[step] ?? labelsRef.current[step.split(":")[0]],
          })
        : setLocal(step),
    [scope, activityId, projectInstanceId, setStep],
  );
  return [jobs ? (jobs.running[scope]?.step ?? "") : local, update];
}

export function elapsed(since: number, now = Date.now()) {
  const seconds = Math.max(0, Math.round((now - since) / 1000));
  return seconds < 60
    ? `${seconds}s`
    : `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}
