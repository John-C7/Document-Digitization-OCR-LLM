// Pure, deterministic analytics helpers derived strictly from real Run and EvalResults data.
// Missing ground truth, missing profiling data, or unmeasured benchmarks stay null / unavailable.
import type { Run } from '../api/types';
import { bestSingle, systemLabel, type DatasetResults, type EvalResults, type EvalScore } from './eval';

export interface ConfidenceBin {
  lo: number;
  hi: number;
  count: number;
  flaggedCount: number;
}

export interface DisagreementCell {
  a: string;
  b: string;
  compared: number;
  disagree: number;
  rate: number | null;
}

export interface DisagreementMatrix {
  engines: string[];
  cells: DisagreementCell[][];
}

export interface StageTiming {
  stage: string;
  totalMs: number;
  share: number;
}

export interface PageTiming {
  page: number;
  totalMs: number;
  peakMemKb: number | null;
  coldStart: boolean | null;
}

export interface LatencySummary {
  totalMs: number;
  stages: StageTiming[];
  perPage: PageTiming[];
  hasProfile: boolean;
  peakMemKb: number | null;
}

export interface WorkflowStats {
  totalWords: number;
  flaggedWords: number;
  flaggedRate: number;
  hasCorrection: boolean;
  changedWords: number;
  revertedWords: number;
  rejectedReasons: [string, number][];
  hasReview: boolean;
  decidedWords: number;
  reviewChanged: number;
  flaggedDecided: number;
  remainingFlagged: number;
  reviewWorkloadPct: number;
}

export interface PageAnalyticsRow {
  index: number;
  lines: number;
  words: number;
  flagged: number;
  flaggedRate: number;
  meanConf: number | null;
  totalMs: number;
  peakMemKb: number | null;
  tableCount: number;
  regionCount: number;
  detector: string;
}

export interface ExperimentRow {
  id: string;
  name: string;
  category: 'single' | 'ensemble' | 'ablation' | 'tuning' | 'llm' | 'research';
  measured: boolean;
  cer: number | null;
  wer: number | null;
  cerNorm: number | null;
  werNorm: number | null;
  items: number | null;
  note?: string;
}

const UNMEASURED_RESEARCH_CONFIGS: { id: string; name: string; keys: string[] }[] = [
  { id: 'adaptive_rover', name: 'Adaptive ROVER', keys: ['adaptive_rover'] },
  {
    id: 'adaptive_rover_preprocess',
    name: 'Adaptive ROVER + preprocessing',
    keys: ['adaptive_rover_preprocess', 'adaptive_rover_preprocessing'],
  },
  { id: 'adaptive_rover_llm', name: 'Adaptive ROVER + LLM', keys: ['adaptive_rover_llm'] },
  { id: 'adaptive_rover_vlm', name: 'Adaptive ROVER + selective VLM', keys: ['adaptive_rover_vlm'] },
];

/** Distribution of word confidences across [0, 1], clamping 1.0 into the final bin. */
export function confidenceHistogram(run: Run, binCount = 10): ConfidenceBin[] {
  const n = Number.isInteger(binCount) && binCount > 0 ? binCount : 10;
  const bins: ConfidenceBin[] = Array.from({ length: n }, (_, i) => ({
    lo: i / n,
    hi: (i + 1) / n,
    count: 0,
    flaggedCount: 0,
  }));

  for (const page of run.pages) {
    for (const line of page.lines) {
      for (const word of line.words) {
        if (!Number.isFinite(word.conf)) continue;
        const clamped = Math.min(1, Math.max(0, word.conf));
        const idx = Math.min(n - 1, Math.floor(clamped * n));
        bins[idx].count += 1;
        if (word.flagged) bins[idx].flaggedCount += 1;
      }
    }
  }
  return bins;
}

/** Pairwise engine disagreement rates computed from word.votes (case-insensitive trimmed). */
export function engineDisagreementMatrix(run: Run): DisagreementMatrix {
  const seen = new Set<string>();
  const engines: string[] = [];

  for (const e of run.engines_used) {
    if (!seen.has(e)) {
      seen.add(e);
      engines.push(e);
    }
  }

  const extras = new Set<string>();
  for (const page of run.pages) {
    for (const line of page.lines) {
      for (const word of line.words) {
        for (const e of Object.keys(word.votes ?? {})) {
          if (!seen.has(e)) extras.add(e);
        }
      }
    }
  }
  for (const e of [...extras].sort((a, b) => a.localeCompare(b))) {
    engines.push(e);
  }

  const k = engines.length;
  const compared: number[][] = Array.from({ length: k }, () => Array(k).fill(0) as number[]);
  const disagree: number[][] = Array.from({ length: k }, () => Array(k).fill(0) as number[]);

  for (const page of run.pages) {
    for (const line of page.lines) {
      for (const word of line.words) {
        const votes = word.votes ?? {};
        for (let i = 0; i < k; i++) {
          const va = votes[engines[i]];
          if (typeof va !== 'string') continue;
          const na = va.trim().toLowerCase();
          compared[i][i] += 1;
          for (let j = i + 1; j < k; j++) {
            const vb = votes[engines[j]];
            if (typeof vb !== 'string') continue;
            const nb = vb.trim().toLowerCase();
            compared[i][j] += 1;
            compared[j][i] += 1;
            if (na !== nb) {
              disagree[i][j] += 1;
              disagree[j][i] += 1;
            }
          }
        }
      }
    }
  }

  const cells: DisagreementCell[][] = engines.map((a, i) =>
    engines.map((b, j) => {
      const c = compared[i][j];
      const d = i === j ? 0 : disagree[i][j];
      return {
        a,
        b,
        compared: c,
        disagree: d,
        rate: c === 0 ? null : i === j ? 0 : d / c,
      };
    }),
  );

  return { engines, cells };
}

function sumFiniteTimings(timings: Record<string, number> | undefined): number {
  let sum = 0;
  for (const value of Object.values(timings ?? {})) {
    if (typeof value === 'number' && Number.isFinite(value) && value >= 0) {
      sum += value;
    }
  }
  return sum;
}

/** Stage-by-stage timing totals and optional memory profile summary across pages. */
export function latencyBreakdown(run: Run): LatencySummary {
  const stageTotals = new Map<string, number>();
  const perPage: PageTiming[] = [];
  let totalMs = 0;
  let hasProfile = false;
  let peakMemKb: number | null = null;

  for (const page of run.pages) {
    const entries = Object.entries(page.timings_ms ?? {});
    let pageTotal = 0;

    if (entries.length > 0) {
      for (const [stage, value] of entries) {
        if (typeof value === 'number' && Number.isFinite(value) && value >= 0) {
          stageTotals.set(stage, (stageTotals.get(stage) ?? 0) + value);
          pageTotal += value;
        }
      }
    } else if (page.profile && typeof page.profile.total_ms === 'number' && Number.isFinite(page.profile.total_ms)) {
      pageTotal = Math.max(0, page.profile.total_ms);
      for (const s of page.profile.stages ?? []) {
        if (typeof s.wall_ms === 'number' && Number.isFinite(s.wall_ms) && s.wall_ms >= 0) {
          stageTotals.set(s.stage, (stageTotals.get(s.stage) ?? 0) + s.wall_ms);
        }
      }
    }

    totalMs += pageTotal;

    let pageMem: number | null = null;
    let coldStart: boolean | null = null;
    if (page.profile != null) {
      hasProfile = true;
      coldStart = typeof page.profile.cold_start === 'boolean' ? page.profile.cold_start : null;
      if (typeof page.profile.peak_mem_kb === 'number' && Number.isFinite(page.profile.peak_mem_kb) && page.profile.peak_mem_kb >= 0) {
        pageMem = page.profile.peak_mem_kb;
        peakMemKb = peakMemKb == null ? pageMem : Math.max(peakMemKb, pageMem);
      }
    }

    perPage.push({
      page: page.index,
      totalMs: pageTotal,
      peakMemKb: pageMem,
      coldStart,
    });
  }

  const stages: StageTiming[] = [...stageTotals.entries()]
    .map(([stage, stageMs]) => ({
      stage,
      totalMs: stageMs,
      share: totalMs > 0 ? stageMs / totalMs : 0,
    }))
    .sort((a, b) => b.totalMs - a.totalMs || a.stage.localeCompare(b.stage));

  return { totalMs, stages, perPage, hasProfile, peakMemKb };
}

/** Word flagging, LLM correction, and human review workload statistics. */
export function correctionAndReviewStats(run: Run): WorkflowStats {
  let totalWords = 0;
  let flaggedWords = 0;

  for (const page of run.pages) {
    for (const line of page.lines) {
      for (const word of line.words) {
        totalWords += 1;
        if (word.flagged) flaggedWords += 1;
      }
    }
  }

  const flaggedRate = totalWords > 0 ? flaggedWords / totalWords : 0;
  const correction = run.correction;
  const hasCorrection = correction != null;
  const changedWords = correction?.changed_words ?? 0;
  const revertedWords = correction?.reverted ?? 0;
  const rejectedReasons: [string, number][] = Object.entries(correction?.rejected_reasons ?? {})
    .filter(([, count]) => typeof count === 'number' && count > 0)
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));

  const review = run.review;
  const hasReview = review != null;
  const decidedWords = review?.summary.decided ?? 0;
  const reviewChanged = review?.summary.changed ?? 0;
  const flaggedDecided = review?.summary.flagged_decided ?? 0;
  const remainingFlagged = Math.max(0, flaggedWords - flaggedDecided);
  const reviewWorkloadPct = totalWords > 0 ? (remainingFlagged / totalWords) * 100 : 0;

  return {
    totalWords,
    flaggedWords,
    flaggedRate,
    hasCorrection,
    changedWords,
    revertedWords,
    rejectedReasons,
    hasReview,
    decidedWords,
    reviewChanged,
    flaggedDecided,
    remainingFlagged,
    reviewWorkloadPct,
  };
}

function countRegions(page: Run['pages'][number]): number {
  const structure = page.structure;
  if (structure && typeof structure === 'object') {
    if (Array.isArray(structure.regions)) return structure.regions.length;
    if (Array.isArray(structure.blocks)) return structure.blocks.length;
  }
  const regionIds = new Set<string>();
  for (const line of page.lines) {
    if (line.region_id) regionIds.add(line.region_id);
  }
  return regionIds.size;
}

/** Per-page metrics table rows derived strictly from each page's recorded data. */
export function perPageAnalysis(run: Run): PageAnalyticsRow[] {
  return run.pages.map((page) => {
    let words = 0;
    let flagged = 0;
    let confSum = 0;
    let confCount = 0;

    for (const line of page.lines) {
      for (const word of line.words) {
        words += 1;
        if (word.flagged) flagged += 1;
        if (Number.isFinite(word.conf)) {
          confSum += word.conf;
          confCount += 1;
        }
      }
    }

    const timingSum = sumFiniteTimings(page.timings_ms);
    const totalMs =
      Object.keys(page.timings_ms ?? {}).length > 0
        ? timingSum
        : page.profile && Number.isFinite(page.profile.total_ms)
          ? Math.max(0, page.profile.total_ms)
          : 0;
    const peakMemKb =
      page.profile && typeof page.profile.peak_mem_kb === 'number' && Number.isFinite(page.profile.peak_mem_kb)
        ? page.profile.peak_mem_kb
        : null;

    return {
      index: page.index,
      lines: page.lines.length,
      words,
      flagged,
      flaggedRate: words > 0 ? flagged / words : 0,
      meanConf: confCount > 0 ? confSum / confCount : null,
      totalMs,
      peakMemKb,
      tableCount: page.tables?.length ?? 0,
      regionCount: countRegions(page),
      detector: page.detector,
    };
  });
}

function resolveEngineLabel(evalData: EvalResults | null, key: string): string {
  const fromData = evalData?.engines?.find((e) => e.name === key)?.label;
  return fromData ?? systemLabel(key);
}

function measuredRow(
  id: string,
  name: string,
  category: ExperimentRow['category'],
  score: EvalScore,
  fallbackItems: number,
  note?: string,
): ExperimentRow {
  return {
    id,
    name,
    category,
    measured: true,
    cer: score.cer,
    wer: score.wer,
    cerNorm: score.cer_norm,
    werNorm: score.wer_norm,
    items: score.items ?? fallbackItems,
    note,
  };
}

function isConfigRecorded(d: DatasetResults | undefined, keys: string[]): boolean {
  if (!d) return false;
  return keys.some((k) => k in d.systems || (d.llm != null && k in d.llm));
}

/**
 * Maps recorded benchmark rows from EvalResults.datasets[dataset] and appends
 * explicitly unmeasured research configurations for entries not present in the file.
 */
export function buildNamedExperiments(evalData: EvalResults | null, dataset: string): ExperimentRow[] {
  const d = evalData?.datasets?.[dataset];
  const rows: ExperimentRow[] = [];

  if (d) {
    const best = bestSingle(d);
    if (best) {
      rows.push(
        measuredRow(
          'best_single',
          `Best single engine (${resolveEngineLabel(evalData, best.name)})`,
          'single',
          best.score,
          d.items,
        ),
      );
    }

    if (d.systems.rover) {
      rows.push(measuredRow('rover', 'Baseline ROVER (default weights)', 'ensemble', d.systems.rover, d.items));
    }
    if (d.systems.rover_equal) {
      rows.push(measuredRow('rover_equal', 'ROVER (equal weights)', 'ablation', d.systems.rover_equal, d.items));
    }
    if (d.systems.rover_no_lexicon) {
      rows.push(
        measuredRow('rover_no_lexicon', 'ROVER (no lexicon bonus)', 'ablation', d.systems.rover_no_lexicon, d.items),
      );
    }
    if (d.preprocess_off?.rover) {
      rows.push(
        measuredRow('rover_preprocess_off', 'ROVER (preprocessing off)', 'ablation', d.preprocess_off.rover, d.items),
      );
    }
    if (d.weight_search?.test_tuned) {
      const ws = d.weight_search;
      rows.push(
        measuredRow(
          'weight_tuned',
          'Dev-tuned weights (held-out test)',
          'tuning',
          ws.test_tuned,
          ws.test_items,
          `Tuned on ${ws.dev_items} dev items, evaluated on ${ws.test_items} held-out test items`,
        ),
      );
    }
    if (d.llm) {
      for (const [mode, score] of Object.entries(d.llm)) {
        const modelSuffix = score.model ? ` (${score.model})` : '';
        const failNote =
          score.failures > 0
            ? `${score.failures} failed item${score.failures === 1 ? '' : 's'} kept consensus`
            : undefined;
        rows.push(measuredRow(`llm_${mode}`, `LLM: ${mode}${modelSuffix}`, 'llm', score, d.items, failNote));
      }
    }
  }

  for (const cfg of UNMEASURED_RESEARCH_CONFIGS) {
    const matchedSystemKey = d ? cfg.keys.find((k) => k in d.systems) : undefined;
    if (d && matchedSystemKey) {
      rows.push(measuredRow(cfg.id, cfg.name, 'research', d.systems[matchedSystemKey], d.items));
    } else if (!isConfigRecorded(d, cfg.keys)) {
      rows.push({
        id: cfg.id,
        name: cfg.name,
        category: 'research',
        measured: false,
        cer: null,
        wer: null,
        cerNorm: null,
        werNorm: null,
        items: null,
        note: 'Not yet benchmarked in eval/results.json',
      });
    }
  }

  return rows;
}

/** Human-readable memory size from kilobytes, or em-dash when unavailable. */
export function formatBytesKb(kb: number | null): string {
  if (kb == null || !Number.isFinite(kb) || kb < 0) return '—';
  if (kb >= 1024 * 1024) return `${(kb / (1024 * 1024)).toFixed(2)} GB`;
  if (kb >= 1024) return `${(kb / 1024).toFixed(1)} MB`;
  return `${Math.round(kb)} KB`;
}
