// Thin fetch wrapper for the backend. Every error carries the server's message, which says how
// to fix the problem; network failures become BackendDown so the studio can say so plainly.
import type {
  ActiveRun,
  CacheClearResponse,
  CacheStatsResponse,
  CollectionSearchResponse,
  CustomFieldSpec,
  Health,
  ReviewOp,
  Run,
  RunEvent,
  RunRequestOptions,
  RunSummary,
  Sample,
  ScriptAnalysis,
  SearchFilters,
  VerificationStatus,
} from './types';
import type { EvalResults } from '../lib/eval';

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
    this.name = 'ApiError';
  }
}

export class BackendDown extends Error {
  constructor() {
    super("Can't reach the backend.");
    this.name = 'BackendDown';
  }
}

async function errorFrom(res: Response): Promise<ApiError> {
  let message = `${res.status} ${res.statusText}`.trim();
  try {
    const body = await res.json();
    if (body && typeof body.error === 'string') message = body.error;
    else if (body && typeof body.detail === 'string') message = body.detail;
    else if (body && Array.isArray(body.detail) && body.detail[0]?.msg) message = String(body.detail[0].msg);
  } catch {
    // not JSON: a proxy error page, keep the status line
  }
  return new ApiError(res.status, message);
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, init);
  } catch (ex) {
    if (ex instanceof DOMException && ex.name === 'AbortError') throw ex;
    throw new BackendDown();
  }
  // The dev proxy answers 502/504 (or 500 with an empty body) when the backend isn't running.
  if ((res.status === 502 || res.status === 503 || res.status === 504) && !res.headers.get('content-type')?.includes('json')) {
    throw new BackendDown();
  }
  if (!res.ok) throw await errorFrom(res);
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

const json = (body: unknown, headers: Record<string, string> = {}): RequestInit => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json', ...headers },
  body: JSON.stringify(body),
});

export const api = {
  health: (signal?: AbortSignal) => request<Health>('/api/health', { signal }),
  samples: () => request<Sample[]>('/api/samples'),
  runs: (q = '', signal?: AbortSignal) =>
    request<RunSummary[]>(q.trim() ? `/api/runs?q=${encodeURIComponent(q.trim())}` : '/api/runs', { signal }),
  activeRuns: () => request<ActiveRun[]>('/api/runs/active'),
  cancelRun: (id: string) => request<{ run_id: string }>(`/api/runs/${encodeURIComponent(id)}/cancel`, { method: 'POST' }),
  review: (id: string, ops: ReviewOp[]) => request<Run>(`/api/runs/${encodeURIComponent(id)}/review`, json({ ops })),
  clearReview: (id: string) => request<Run>(`/api/runs/${encodeURIComponent(id)}/review`, { method: 'DELETE' }),
  run: (id: string, signal?: AbortSignal) => request<Run>(`/api/runs/${encodeURIComponent(id)}`, { signal }),
  deleteRun: (id: string) => request<void>(`/api/runs/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  correct: (
    id: string,
    body: { mode: 'constrained' | 'free'; preset: string; provider: string; model: string; vision: boolean; bypass_cache?: boolean },
    geminiKey?: string,
  ) =>
    request<Run>(
      `/api/runs/${encodeURIComponent(id)}/correct`,
      // The key goes in a header for this one request. It is never stored by the studio.
      json(body, geminiKey ? { 'X-Gemini-Key': geminiKey } : {}),
    ),
  clearCorrection: (id: string) => request<Run>(`/api/runs/${encodeURIComponent(id)}/correct`, { method: 'DELETE' }),
  score: (id: string, groundTruth: string) =>
    request<Run>(`/api/runs/${encodeURIComponent(id)}/score`, json({ ground_truth: groundTruth })),
  evalResults: (signal?: AbortSignal) => request<EvalResults>('/api/eval', { signal }),
  search: (filters: SearchFilters, signal?: AbortSignal) => {
    const params = new URLSearchParams();
    if (filters.q != null && filters.q.trim()) params.set('q', filters.q.trim());
    if (filters.mode) params.set('mode', filters.mode);
    if (filters.doc_id) params.set('doc_id', filters.doc_id);
    if (filters.name) params.set('name', filters.name);
    if (filters.date_from) params.set('date_from', filters.date_from);
    if (filters.date_to) params.set('date_to', filters.date_to);
    if (filters.corrected !== undefined) params.set('corrected', String(filters.corrected));
    if (filters.reviewed !== undefined) params.set('reviewed', String(filters.reviewed));
    if (filters.engine) params.set('engine', filters.engine);
    if (filters.min_conf !== undefined) params.set('min_conf', String(filters.min_conf));
    if (filters.limit !== undefined) params.set('limit', String(filters.limit));
    const qs = params.toString();
    return request<CollectionSearchResponse>(qs ? `/api/search?${qs}` : '/api/search', { signal });
  },
  reindexSearch: () => request<{ indexed: number }>('/api/search/reindex', { method: 'POST' }),
  extract: (id: string, body: { custom_fields?: CustomFieldSpec[]; include_tables?: boolean } = {}) =>
    request<Run>(`/api/runs/${encodeURIComponent(id)}/extract`, json(body)),
  verifyExtractedField: (
    id: string,
    body: { field_id: string; status: VerificationStatus; value?: string },
  ) => request<Run>(`/api/runs/${encodeURIComponent(id)}/extract/verify`, json(body)),
  scripts: (id: string, signal?: AbortSignal) =>
    request<ScriptAnalysis>(`/api/runs/${encodeURIComponent(id)}/scripts`, { signal }),
  getCacheStats: (signal?: AbortSignal) => request<CacheStatsResponse>('/api/cache/stats', { signal }),
  clearCache: () => request<CacheClearResponse>('/api/cache', { method: 'DELETE' }),
  exportUrl: (id: string, fmt: ExportFormat) =>
    fmt === 'pdf_searchable'
      ? `/api/runs/${encodeURIComponent(id)}/export/pdf?mode=searchable`
      : `/api/runs/${encodeURIComponent(id)}/export/${fmt}`,
};

export type ExportFormat = 'txt' | 'md' | 'json' | 'alto' | 'page' | 'pdf' | 'pdf_searchable' | 'csv';

export interface RunInput {
  file?: File;
  sampleId?: string;
  options: RunRequestOptions;
  groundTruth?: string;
}

/** The server stopped the run (POST /api/runs/{id}/cancel); nothing was saved. */
export class RunCancelled extends Error {
  runId: string;
  constructor(runId: string) {
    super('The run was stopped.');
    this.runId = runId;
    this.name = 'RunCancelled';
  }
}

/** POST /api/runs?stream=1 and call onEvent for each NDJSON line. Resolves with the run; rejects with
 *  RunCancelled when the server stopped it. */
export async function streamRun(input: RunInput, onEvent: (ev: RunEvent) => void, signal?: AbortSignal): Promise<Run> {
  const form = new FormData();
  if (input.file) form.append('file', input.file, input.file.name);
  else if (input.sampleId) form.append('sample_id', input.sampleId);
  form.append('options', JSON.stringify(input.options));
  if (input.groundTruth && input.groundTruth.trim()) form.append('ground_truth', input.groundTruth);

  let res: Response;
  try {
    res = await fetch('/api/runs?stream=1', { method: 'POST', body: form, signal });
  } catch (ex) {
    if (ex instanceof DOMException && ex.name === 'AbortError') throw ex;
    throw new BackendDown();
  }
  if ((res.status === 502 || res.status === 504) && !res.headers.get('content-type')?.includes('json')) throw new BackendDown();
  if (!res.ok) throw await errorFrom(res); // validation errors arrive before the stream starts
  if (!res.body) throw new ApiError(500, 'The server sent an empty response.');

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  const out: { run: Run | null; cancelled: string | null } = { run: null, cancelled: null };

  const handle = (line: string) => {
    if (!line.trim()) return;
    let ev: RunEvent;
    try {
      ev = JSON.parse(line) as RunEvent;
    } catch {
      return; // a partial or garbled line: skip it rather than abort the run
    }
    onEvent(ev);
    if (ev.type === 'result') out.run = ev.run;
    if (ev.type === 'cancelled') out.cancelled = ev.run_id;
    if (ev.type === 'error') throw new ApiError(ev.status, ev.error);
  };

  for (;;) {
    const { value, done } = await reader.read();
    if (value) buffer += decoder.decode(value, { stream: true });
    let nl: number;
    while ((nl = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, nl);
      buffer = buffer.slice(nl + 1);
      handle(line);
    }
    if (done) break;
  }
  buffer += decoder.decode();
  handle(buffer);
  if (out.cancelled) throw new RunCancelled(out.cancelled);
  if (!out.run) throw new ApiError(500, 'The run ended without a result. Check the backend log.');
  return out.run;
}
