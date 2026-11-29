// Types for src/data/results.json, written by eval/run_eval.py. The file is regenerated whenever
// the evaluation runs, so every field the page needs is read defensively: a missing section is
// left out, never filled in by hand.
import raw from '../data/results.json';
import type { EngineStatus, Score } from '../api/types';

export interface EvalScore extends Score {
  items?: number;
}

export interface CalibrationBin {
  lo: number;
  hi: number;
  n: number;
  accuracy: number | null;
}

export interface Calibration {
  words: number;
  ece: number;
  bins: CalibrationBin[];
  flagged: number;
  flagged_error_rate: number;
  unflagged_error_rate: number;
  errors_caught_by_flags: number;
}

export interface WeightSearch {
  dev_items: number;
  test_items: number;
  weights: Record<string, number>;
  test_tuned: EvalScore;
  test_default: EvalScore;
  test_paddle: EvalScore;
}

export interface LlmScore extends EvalScore {
  failures: number;
  model: string | null;
}

export interface DatasetResults {
  items: number;
  systems: Record<string, EvalScore>;
  ablation?: Record<string, EvalScore>;
  calibration?: Calibration;
  seconds_per_item?: number;
  weight_search?: WeightSearch;
  preprocess_off?: Record<string, EvalScore>;
  llm?: Record<string, LlmScore>;
}

export interface EvalResults {
  version: string;
  generated: string;
  machine: string;
  commit?: string;
  command?: string;
  datasets: Record<string, DatasetResults>;
  engines?: EngineStatus[];
}

export const results = raw as unknown as EvalResults;

export const DATASET_LABEL: Record<string, string> = {
  iam: 'IAM test lines',
  samples: 'Bundled samples',
};

export function datasetLabel(name: string, d: DatasetResults): string {
  if (name === 'iam') return `IAM subset (${d.items} lines)`;
  if (name === 'samples') return `Bundled samples (${d.items} pages)`;
  return `${name} (${d.items})`;
}

/** Order datasets: IAM first (the standard benchmark), then the rest. */
export function datasetNames(r: EvalResults = results): string[] {
  const names = Object.keys(r.datasets ?? {});
  return names.sort((a, b) => (a === 'iam' ? -1 : b === 'iam' ? 1 : a.localeCompare(b)));
}

const SYSTEM_LABEL: Record<string, string> = {
  rover: 'ROVER (default weights)',
  rover_equal: 'ROVER (equal weights)',
  rover_no_lexicon: 'ROVER (no lexicon bonus)',
};

export function systemLabel(key: string): string {
  if (SYSTEM_LABEL[key]) return SYSTEM_LABEL[key];
  const e = results.engines?.find((x) => x.name === key);
  return e?.label ?? key;
}

/** The engine with the lowest CER among the single engines of a dataset. */
export function bestSingle(d: DatasetResults): { name: string; score: EvalScore } | null {
  let best: { name: string; score: EvalScore } | null = null;
  for (const [name, s] of Object.entries(d.systems)) {
    if (name.startsWith('rover')) continue;
    if (!best || s.cer < best.score.cer) best = { name, score: s };
  }
  return best;
}
