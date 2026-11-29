import type { RunEvent } from '../api/types';

export type StepStatus = 'pending' | 'running' | 'done' | 'skip';

export interface Step {
  key: string; // preprocess | detect | read:<engine> | rover
  status: StepStatus;
  ms: number;
  reason?: string;
}

export interface Progress {
  steps: Step[];
  pages: number;
  page: number; // page being processed (0-based)
  lines: number | null; // detected lines so far (summed over pages)
  detector?: string;
  skew?: number;
}

export function initialProgress(engines: string[]): Progress {
  const keys = ['preprocess', 'detect', ...engines.map((e) => `read:${e}`), 'rover'];
  return { steps: keys.map((key) => ({ key, status: 'pending', ms: 0 })), pages: 1, page: 0, lines: null };
}

export function applyEvent(p: Progress, ev: RunEvent): Progress {
  if (ev.type !== 'progress') return p;
  if (ev.stage === 'queued') return { ...p, pages: ev.pages ?? p.pages };
  const page = ev.page ?? p.page;
  const next: Progress = { ...p, page };
  if (ev.stage === 'detect' && ev.status === 'done') {
    next.lines = (page === 0 ? 0 : (p.lines ?? 0)) + (ev.lines ?? 0);
    next.detector = ev.detector ?? p.detector;
  }
  if (ev.stage === 'preprocess' && ev.status === 'done' && ev.skew_deg != null && page === 0) next.skew = ev.skew_deg;
  let found = false;
  next.steps = p.steps.map((s) => {
    if (s.key !== ev.stage) return s;
    found = true;
    if (ev.status === 'start') return { ...s, status: 'running' };
    if (ev.status === 'done') return { ...s, status: 'done', ms: s.ms + (ev.ms ?? 0) };
    return { ...s, status: 'skip', reason: ev.reason ?? undefined };
  });
  if (!found && ev.stage.startsWith('read:')) {
    // an engine we didn't expect (shouldn't happen): show it rather than drop it
    const rover = next.steps.findIndex((s) => s.key === 'rover');
    const st: Step = { key: ev.stage, status: ev.status === 'start' ? 'running' : ev.status === 'done' ? 'done' : 'skip', ms: ev.ms ?? 0, reason: ev.reason };
    next.steps = [...next.steps.slice(0, rover), st, ...next.steps.slice(rover)];
  }
  return next;
}

/** After the result: a stage the backend never reported was not run (e.g. an engine it skipped). */
export function finishProgress(p: Progress, enginesUsed: string[]): Progress {
  return {
    ...p,
    steps: p.steps.map((s) => {
      if (s.status === 'done' || s.status === 'skip') return s;
      const engine = s.key.startsWith('read:') ? s.key.slice(5) : null;
      if (engine && enginesUsed.includes(engine)) return { ...s, status: 'done' };
      return { ...s, status: 'skip', reason: engine ? 'not run by the backend' : undefined };
    }),
  };
}
