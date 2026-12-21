// The HTTP contract between the studio and backend/docdigitize/api.py.
// Source of truth: backend/docdigitize/{api,runs,correct,metrics}.py. Keep in step when either changes.

export type EngineName = 'paddle' | 'crnn' | 'tesseract' | 'easyocr';
export type Box = [number, number, number, number]; // x0, y0, x1, y1 in page pixels
export type Stage = 'original' | 'deskewed' | 'normalized' | 'enhanced' | 'binary';

export interface EngineStatus {
  name: EngineName; label: string; state: 'idle' | 'loading' | 'ready' | 'unavailable';
  error: string | null; version: string; model: string; case_aware: boolean; description: string; load_ms: number;
}

export interface Health {
  status: 'ok'; version: string; engines: EngineStatus[]; default_weights: Record<EngineName, number>;
  presets: string[]; // standard | historical | form | tabular
  llm: { provider: 'gemini' | 'openai'; gemini_key_configured: boolean; gemini_model: string;
         openai_base_url: string; openai_model: string | null };
  limits: { max_upload_mb: number; max_pdf_pages: number };
}

export interface Sample { id: string; title: string; description: string; image_url: string; ground_truth: string | null }

export interface RunOptions {
  preprocess: { deskew: boolean; normalize_illumination: boolean; binarization: 'sauvola' | 'otsu' };
  engines: EngineName[];
  weights: Partial<Record<EngineName, number>>; // 0..5; 0 = skipped unless run_zero_weight is true
  run_zero_weight?: boolean;
}

export interface Word {
  text: string;
  conf: number;                              // 0..1, the winning share of the ROVER vote
  votes: Record<string, string | null>;      // engine -> its word in this slot; null = "no word here"
  support: string[];                         // engines whose word won
  box: Box | null;                           // word box when the detector gave one
  flagged: boolean;                          // conf < 0.6: shown highlighted; the only words constrained correction may change
  raw_confs?: Record<string, number | null>; // raw per-engine confidence values
  agreement?: number;                        // fraction of active engines agreeing with the winner
  calibrated_conf?: number | null;           // temperature-scaled confidence estimate
  flag_reasons?: string[];                   // deterministic uncertainty reason codes
  risk_score?: number;                       // 0..1 risk-aware review priority score
}

export interface Line {
  id: number; box: Box; quad: number[][]; text: string; conf: number;
  hypotheses: Record<string, { text: string; conf: number | null }>;
  words: Word[];
  region_id?: string | null;
  reading_order?: number | null;
}

export interface Page {
  index: number; width: number; height: number; skew_deg: number; detector: string;
  timings_ms: Record<string, number>;        // preprocess, detect, read:<engine>, rover
  images: Record<Stage, string>;             // URLs (JPEG)
  lines: Line[];
  structure?: Record<string, unknown> | null;
  tables?: Record<string, unknown>[];
}

export type DiffOp =
  | { op: 'equal'; text: string }
  | { op: 'replace'; before: string; after: string }
  | { op: 'delete'; before: string }
  | { op: 'insert'; after: string };

export interface Correction {
  mode: 'constrained' | 'free'; preset: string; provider: string | null; model: string | null; vision: boolean;
  pages: Record<string, string[]>;           // page index -> corrected lines
  diffs: Record<string, DiffOp[]>;           // page index -> word diff vs consensus
  words?: Record<string, string[][]>;        // page index -> per line, the LLM's reading of each consensus word (008)
  changed_words: number; flagged_words: number; reverted: number; notes: string[]; seconds: number; created_at: string;
}

export interface Score { cer: number; wer: number; cer_norm: number; wer_norm: number; ref_chars: number; ref_words: number }

// Proofreading (spec 008). A word's address is "<page index>:<line id>:<word index>" in the consensus.
export type ReviewAction = 'accept' | 'edit' | 'clear';
export interface Decision { action: 'accept' | 'edit'; text: string; at: string } // text "" = the word was removed
export interface Review {
  decisions: Record<string, Decision>;
  summary: { decided: number; changed: number; flagged: number; flagged_decided: number };
  updated_at: string;
}
export interface ReviewOp { page: number; line: number; word: number; action: ReviewAction; text?: string }

export interface Run {
  id: string; version: string; created_at: string;
  source: { name: string; kind: 'upload' | 'sample'; sample_id: string | null; pages: number };
  options: RunOptions;
  engines_used: EngineName[];
  engines?: { name: EngineName; label: string; version: string; model: string; case_aware: boolean }[]; // as run
  pages: Page[];
  summary: { lines: number; words: number; flagged: number; mean_conf: number; seconds: number };
  text: string;                              // ROVER consensus, pages separated by a blank line
  correction: Correction | null;
  review: Review | null;
  // The text every export uses, per page index, per line, per consensus word: the reviewer's decision,
  // else the correction's reading of that word, else the consensus word ("" = removed).
  final: Record<string, string[][]>;
  ground_truth: string | null;               // auto-filled for samples
  metrics: { consensus: Score; engines: Record<string, Score>; corrected: Score | null; reviewed?: Score | null } | null;
}

export interface RunSummary { id: string; name: string; created_at: string; pages: number; lines: number;
  mean_conf: number; corrected: boolean; thumb: string | null;
  reviewed: [number, number] | null;          // [flagged words checked, flagged words]
  // with ?q= (spec 010): how often the query occurs and a snippet around the first hit
  hits?: number; match?: { before: string; hit: string; after: string } }

// GET /api/runs/active (spec 009)
export interface ActiveRun { run_id: string; name: string; state: 'waiting' | 'running'; stage: string; page: number; pages: number }

// POST /api/runs?stream=1 (multipart: file | sample_id, options = JSON.stringify(RunOptions), ground_truth?)
// answers application/x-ndjson, one event per line:
export type RunEvent =
  | { type: 'accepted'; run_id: string }    // first event: the id the run will have (cancel with it)
  | { type: 'progress'; stage: string; status: 'start' | 'done' | 'skip'; page?: number; ms?: number;
      lines?: number; detector?: string; skew_deg?: number; reason?: string; pages?: number }
  // stage: queued | preprocess | detect | read:<engine> | rover
  | { type: 'result'; run: Run }
  | { type: 'cancelled'; run_id: string }   // POST /api/runs/{id}/cancel stopped it; nothing was saved
  | { type: 'error'; status: number; error: string };

// Other endpoints
// GET    /api/health -> Health          GET /api/samples -> Sample[]     GET /api/samples/{id}/image -> PNG
// GET    /api/runs?q= -> RunSummary[]   GET /api/runs/{id} -> Run        DELETE /api/runs/{id} -> 204
// GET    /api/runs/active -> ActiveRun[]   POST /api/runs/{id}/cancel -> 202 (404 if not running)
// POST   /api/runs/{id}/review  JSON {ops: ReviewOp[]} -> Run (422 if any op is bad; nothing saved)
// DELETE /api/runs/{id}/review -> Run
// POST   /api/runs/{id}/correct  JSON {mode, preset, provider?, model?, vision} (+ header X-Gemini-Key) -> Run
// DELETE /api/runs/{id}/correct -> Run
// POST   /api/runs/{id}/score    JSON {ground_truth} -> Run
// GET    /api/runs/{id}/export/{txt|md|json|alto|page|pdf} -> file download (page: .xml, or .zip for several pages)
// GET    /api/eval -> EvalResults (same file as src/data/results.json)
// Errors: JSON {error: string} with 4xx/5xx; show the message, it says how to fix the problem.
