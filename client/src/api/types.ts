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
  limits: { max_upload_mb: number; max_pdf_pages: number;
            max_batch_files?: number; max_batch_mb?: number;
            max_image_pixels?: number; max_image_dimension?: number;
            require_cloud_consent?: boolean; max_ocr_workers?: number };
}

/** What a run request sends. Without `weights` the backend uses the defaults for the CRNN it loaded. */
export type RunRequestOptions = Omit<RunOptions, 'weights'> & Partial<Pick<RunOptions, 'weights'>>;

export interface Sample { id: string; title: string; description: string; image_url: string; ground_truth: string | null }

export interface RunOptions {
  preprocess: { deskew: boolean; normalize_illumination: boolean; binarization: 'sauvola' | 'otsu' };
  engines: EngineName[];
  weights: Partial<Record<EngineName, number>>; // 0..5; 0 = skipped unless run_zero_weight is true
  run_zero_weight?: boolean;
  detector?: 'auto' | 'paddle' | 'htr' | 'htr_det' | 'onnx_db' | 'projection';
  routing_mode?: 'all' | 'cascade';
  crop_pad?: number;
  analyze_structure?: boolean;
  detect_tables?: boolean;
  max_workers?: number;
  page_workers?: number;
  profile?: boolean;
  coherence_rescore?: boolean;
  coherence_backend?: 'ngram' | 'mlm_onnx';
  coherence_lambda?: number;
  coherence_lock_threshold?: number;
  coherence_min_delta?: number;
  dictionary_postprocess?: boolean;
  dictionary_scope?: 'uncertain' | 'all';
  multiview_retry_below?: number | null;
  bypass_cache?: boolean;
  writer_id?: string | null;
}

export interface CacheStats {
  tier1_hits: number;
  tier1_misses: number;
  tier2_hits: number;
  tier2_rejects: number;
  tier3_hits: number;
  tier3_misses: number;
  tier4_lexicon_boosts?: number;
  tier4_proto_hits?: number;
  tier4_proto_rejects?: number;
  tier4_cascade_skips?: number;
  tier4_saved_ms?: number;
  writer_profile_words?: number;
  saved_ms: number;
}

export interface CacheStatsResponse extends CacheStats {
  enabled: boolean;
  db_path: string;
  entries: number;
  size_bytes: number;
  size_mb: number;
  max_mb: number;
  ttl_days: number;
  hit_rate: number;
}

export interface CacheClearResponse {
  cleared: boolean;
  removed_entries: number;
  size_bytes: number;
}

export interface CoherenceEdit {
  line_id: number;
  word_idx: number;
  original: string;
  replacement: string;
  candidates_scored: number;
  ocr_score: number;
  lm_score: number;
  margin: number;
  backend: string;
  reason: string;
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
  hypotheses: Record<string, { text: string; conf: number | null; alternatives?: [string, number][] }>;
  words: Word[];
  region_id?: string | null;
  reading_order?: number | null;
}

export interface Page {
  index: number; width: number; height: number; skew_deg: number; detector: string;
  timings_ms: Record<string, number>;        // preprocess, detect, read:<engine>, rover
  images: Record<Stage, string>;             // URLs (JPEG)
  lines: Line[];
  coherence_edits?: CoherenceEdit[];
  structure?: Record<string, unknown> | null;
  tables?: Record<string, unknown>[];
  cache_stats?: CacheStats | null;
  profile?: { page_index: number; total_ms: number; peak_mem_kb: number | null;
              stages: { stage: string; wall_ms: number; cpu_ms: number; peak_mem_kb: number | null }[];
              cold_start: boolean;
              cache_stats?: CacheStats | null } | null;
}

export type DiffOp =
  | { op: 'equal'; text: string }
  | { op: 'replace'; before: string; after: string }
  | { op: 'delete'; before: string }
  | { op: 'insert'; after: string };

export interface CorrectionAuditEntry {
  word_id: string; line_id: number; word_index: number;
  original: string; alternatives: string[]; suggested: string; applied: string;
  source: string; provider: string | null; model: string | null;
  correction_conf: number | null; ocr_conf: number;
  status: 'accepted' | 'rejected' | 'unchanged' | 'pending_review';
  rejection_reason: string | null;
}

export interface Correction {
  mode: 'constrained' | 'free' | 'disabled'; preset: string; provider: string | null; model: string | null; vision: boolean;
  strategy?: 'default' | 'votes_only';
  pages: Record<string, string[]>;           // page index -> corrected lines
  diffs: Record<string, DiffOp[]>;           // page index -> word diff vs consensus
  words?: Record<string, string[][]>;        // page index -> per line, the LLM's reading of each consensus word (008)
  audit?: Record<string, CorrectionAuditEntry[]>;
  rejected_reasons?: Record<string, number>;
  changed_words: number; flagged_words: number; reverted: number; notes: string[]; seconds: number; created_at: string;
}

export interface BatchItem {
  item_id: string; filename: string; sha256: string; size_bytes: number;
  state: 'pending' | 'running' | 'completed' | 'failed' | 'skipped' | 'cancelled';
  run_id: string | null; error: string | null; skipped_reason: string | null; duplicate_of: string | null;
  attempts: number; started_at: string | null; finished_at: string | null;
}

export interface BatchProgress {
  total: number; completed: number; failed: number; skipped: number;
  cancelled: number; pending: number; running: number; percent: number;
}

export interface BatchJob {
  batch_id: string;
  state: 'queued' | 'running' | 'completed' | 'partial_failure' | 'failed' | 'cancelled';
  created_at: string; updated_at: string;
  options: Record<string, unknown>;
  items: BatchItem[];
  progress: BatchProgress;
}

export interface VLMUsageSummary {
  requests: number; succeeded: number; failed: number; crops_sent: number;
  prompt_tokens: number; completion_tokens: number; estimated_cost_usd: number; total_ms: number;
}

export interface VLMRegionResult {
  region_id: string; line_id: number; word_indices: number[]; box: Box;
  original_text: string; alternatives: string[]; ocr_conf: number;
  suggested_text: string | null; vlm_conf: number | null;
  accepted: boolean; rejection_reason: string | null; final_tier: string;
  reasoning: string | null; error: string | null;
  provider: string | null; model: string | null;
  latency_ms: number; prompt_tokens: number; completion_tokens: number;
}

export interface VLMFallbackResult {
  provider: string | null; model: string | null;
  local_only: boolean; cloud_consent: boolean;
  regions: VLMRegionResult[]; usage: VLMUsageSummary;
  skipped_regions: number; notes: string[];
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

export type ExtractionFieldType = 'name' | 'date' | 'address' | 'reference_number' | 'title' | 'table' | 'key_value' | 'custom';
export type VerificationStatus = 'unverified' | 'verified' | 'rejected' | 'edited';

export interface SourceLocation {
  page: number;
  line_id: number | null;
  word_indices: number[];
  box: Box | null;
}

export interface ExtractedField {
  field_id: string;
  field_type: ExtractionFieldType;
  label: string;
  value: string;
  source_text: string;
  source_location: SourceLocation;
  confidence: number;
  uncertainty: number;
  extraction_method: string;
  verification_status: VerificationStatus;
  verified_value?: string | null;
}

export interface CustomFieldSpec {
  label: string;
  pattern: string;
  field_type?: ExtractionFieldType;
}

export interface ExtractionResult {
  fields: ExtractedField[];
  custom_specs?: CustomFieldSpec[];
  extracted_at: string;
  summary: {
    total: number;
    verified: number;
    rejected: number;
    edited: number;
    unverified: number;
    by_type: Record<string, number>;
  };
}

export interface SearchMatchLocation {
  page: number;
  line_id: number | null;
  li: number;
  word_index: number | null;
  last_word: number | null;
  box: Box | null;
  text: string;
  snippet: { before: string; hit: string; after: string };
}

export interface CollectionSearchHit extends RunSummary {
  score: number;
  match_mode: 'lexical' | 'semantic' | 'hybrid';
  engines_used: string[];
  locations: SearchMatchLocation[];
}

export interface CollectionSearchResponse {
  query: string;
  mode: 'lexical' | 'semantic' | 'hybrid';
  total_indexed: number;
  results: CollectionSearchHit[];
}

export interface SearchFilters {
  q?: string;
  mode?: 'lexical' | 'semantic' | 'hybrid';
  doc_id?: string;
  name?: string;
  date_from?: string;
  date_to?: string;
  corrected?: boolean;
  reviewed?: boolean;
  engine?: string;
  min_conf?: number;
  limit?: number;
}

export interface ScriptAnalysis {
  primary_script: string;
  mixed_script: boolean;
  experimental: boolean;
  scripts: Record<string, { chars: number; ratio: number }>;
  recommended_engines: string[];
  excluded_engines: { engine: string; reason: string }[];
  notes: string[];
}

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
  extraction?: ExtractionResult | null;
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
  // stage: queued | preprocess | detect | read:<engine> | rover | tables
  | { type: 'result'; run: Run }
  | { type: 'cancelled'; run_id: string }   // POST /api/runs/{id}/cancel stopped it; nothing was saved
  | { type: 'error'; status: number; error: string };

// Other endpoints
// GET    /api/health -> Health          GET /api/samples -> Sample[]     GET /api/samples/{id}/image -> PNG
// GET    /api/runs?q= -> RunSummary[]   GET /api/runs/{id} -> Run        DELETE /api/runs/{id} -> 204
// GET    /api/runs/active -> ActiveRun[]   POST /api/runs/{id}/cancel -> 202 (404 if not running)
// POST   /api/runs/{id}/review  JSON {ops: ReviewOp[]} -> Run (422 if any op is bad; nothing saved)
// DELETE /api/runs/{id}/review -> Run
// POST   /api/runs/{id}/correct  JSON {mode, preset, provider?, model?, vision, strategy?, local_only?, cloud_consent?} (+ header X-Gemini-Key) -> Run
// DELETE /api/runs/{id}/correct -> Run
// POST   /api/runs/{id}/vlm-fallback  JSON {provider?, model?, local_only?, cloud_consent?, ...} (+ header X-Gemini-Key) -> {run_id, pages}
// POST   /api/runs/{id}/score    JSON {ground_truth} -> Run
// GET    /api/runs/{id}/export/{txt|md|json|alto|page|pdf|csv} -> file download (page: .xml, or .zip for several pages)
// POST   /api/batches (multipart files[], options?, dedupe?) -> 202 BatchJob
// GET    /api/batches -> BatchJob[]      GET /api/batches/{id} -> BatchJob
// POST   /api/batches/{id}/cancel -> 202 BatchJob    POST /api/batches/{id}/retry -> 202 BatchJob
// GET    /api/batches/{id}/export/{json|csv|txt} -> file download
// GET    /api/eval -> EvalResults (same file as src/data/results.json)
// GET    /api/search?q=&mode=&doc_id=&name=&date_from=&date_to=&corrected=&reviewed=&engine=&min_conf=&limit= -> CollectionSearchResponse
// POST   /api/search/reindex -> {indexed: number}
// POST   /api/runs/{id}/extract JSON {custom_fields?, include_tables?} -> Run
// POST   /api/runs/{id}/extract/verify JSON {field_id, status, value?} -> Run
// GET    /api/runs/{id}/scripts -> ScriptAnalysis
// GET    /api/cache/stats -> CacheStatsResponse
// DELETE /api/cache -> CacheClearResponse
// Errors: JSON {error: string} with 4xx/5xx; show the message, it says how to fix the problem.
