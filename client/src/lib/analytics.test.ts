import { describe, expect, it } from 'vitest';
import {
  buildNamedExperiments,
  confidenceHistogram,
  correctionAndReviewStats,
  engineDisagreementMatrix,
  formatBytesKb,
  latencyBreakdown,
  perPageAnalysis,
} from './analytics';
import type { EvalResults } from './eval';
import { makeRun } from './testRun';

describe('confidenceHistogram', () => {
  it('returns empty bins for a run with no words', () => {
    const run = makeRun([[]]);
    const bins = confidenceHistogram(run);
    expect(bins).toHaveLength(10);
    expect(bins.every((b) => b.count === 0 && b.flaggedCount === 0)).toBe(true);
    expect(bins[0].lo).toBe(0);
    expect(bins[9].hi).toBe(1);
  });

  it('buckets confidences across [0, 1], clamps 1.0 into the last bin, and tracks flagged counts', () => {
    const run = makeRun([
      [
        [
          ['low', 0.05],
          ['edge', 0.59],
          ['mid', 0.6],
          ['perfect', 1.0],
          ['over', 1.2],
          ['under', -0.1],
        ],
      ],
    ]);
    const bins = confidenceHistogram(run, 10);
    expect(bins[0]).toMatchObject({ count: 2, flaggedCount: 2 }); // 0.05 and clamped -0.1
    expect(bins[5]).toMatchObject({ count: 1, flaggedCount: 1 }); // 0.59
    expect(bins[6]).toMatchObject({ count: 1, flaggedCount: 0 }); // 0.6
    expect(bins[9]).toMatchObject({ count: 2, flaggedCount: 0 }); // 1.0 and clamped 1.2
    const total = bins.reduce((acc, b) => acc + b.count, 0);
    expect(total).toBe(6);
  });

  it('skips words with non-finite confidence values', () => {
    const run = makeRun([
      [
        [
          ['valid', 0.85],
          ['nan', Number.NaN],
          ['inf', Number.POSITIVE_INFINITY],
          ['ninf', Number.NEGATIVE_INFINITY],
        ],
      ],
    ]);
    const bins = confidenceHistogram(run, 10);
    expect(bins[8]).toMatchObject({ count: 1, flaggedCount: 0 });
    expect(bins.reduce((acc, b) => acc + b.count, 0)).toBe(1);
  });
});

describe('engineDisagreementMatrix', () => {
  it('compares engine votes case-insensitively and handles missing votes and diagonals', () => {
    const run = makeRun([
      [
        [
          ['Hello', 0.9, { paddle: 'Hello', crnn: ' HELLO ', tesseract: 'Hallo' }],
          ['world', 0.8, { paddle: 'world', crnn: null, tesseract: 'world' }],
        ],
      ],
    ]);
    const matrix = engineDisagreementMatrix(run);
    expect(matrix.engines).toEqual(['paddle', 'crnn', 'tesseract']);

    const cell = (a: string, b: string) => {
      const i = matrix.engines.indexOf(a);
      const j = matrix.engines.indexOf(b);
      return matrix.cells[i][j];
    };

    expect(cell('paddle', 'paddle')).toEqual({ a: 'paddle', b: 'paddle', compared: 2, disagree: 0, rate: 0 });
    expect(cell('crnn', 'crnn')).toEqual({ a: 'crnn', b: 'crnn', compared: 1, disagree: 0, rate: 0 });
    expect(cell('paddle', 'crnn')).toEqual({ a: 'paddle', b: 'crnn', compared: 1, disagree: 0, rate: 0 });
    expect(cell('paddle', 'tesseract')).toEqual({ a: 'paddle', b: 'tesseract', compared: 2, disagree: 1, rate: 0.5 });
    expect(cell('crnn', 'tesseract')).toEqual({ a: 'crnn', b: 'tesseract', compared: 1, disagree: 1, rate: 1 });
  });

  it('returns null rate when a pair has zero compared words and includes extra vote keys', () => {
    const run = makeRun([[[['a', 0.9, { paddle: 'a', easyocr: 'b' }]]]]);
    const matrix = engineDisagreementMatrix(run);
    expect(matrix.engines).toEqual(['paddle', 'crnn', 'tesseract', 'easyocr']);
    const crnnDiag = matrix.cells[1][1];
    expect(crnnDiag).toEqual({ a: 'crnn', b: 'crnn', compared: 0, disagree: 0, rate: null });
    const paddleEasy = matrix.cells[0][3];
    expect(paddleEasy).toEqual({ a: 'paddle', b: 'easyocr', compared: 1, disagree: 1, rate: 1 });
  });
});

describe('latencyBreakdown', () => {
  it('aggregates timings across pages and reports unprofiled memory cleanly', () => {
    const run = makeRun([[[['one', 0.9]]], [[['two', 0.9]]]]);
    run.pages[0].timings_ms = { preprocess: 100, detect: 200, 'read:paddle': 700 };
    run.pages[1].timings_ms = { preprocess: 150, detect: 250, 'read:paddle': 600 };

    const summary = latencyBreakdown(run);
    expect(summary.totalMs).toBe(2000);
    expect(summary.hasProfile).toBe(false);
    expect(summary.peakMemKb).toBeNull();
    expect(summary.stages[0]).toEqual({ stage: 'read:paddle', totalMs: 1300, share: 0.65 });
    expect(summary.stages[1]).toEqual({ stage: 'detect', totalMs: 450, share: 0.225 });
    expect(summary.stages[2]).toEqual({ stage: 'preprocess', totalMs: 250, share: 0.125 });
    expect(summary.perPage).toEqual([
      { page: 0, totalMs: 1000, peakMemKb: null, coldStart: null },
      { page: 1, totalMs: 1000, peakMemKb: null, coldStart: null },
    ]);
  });

  it('extracts profile memory and falls back to profile.total_ms when timings_ms is empty', () => {
    const run = makeRun([[[['one', 0.9]]], [[['two', 0.9]]]]);
    run.pages[0].profile = {
      page_index: 0,
      total_ms: 400,
      peak_mem_kb: 20480,
      stages: [{ stage: 'preprocess', wall_ms: 100, cpu_ms: 90, peak_mem_kb: 20480 }],
      cold_start: true,
    };
    run.pages[1].profile = {
      page_index: 1,
      total_ms: 600,
      peak_mem_kb: 51200,
      stages: [{ stage: 'detect', wall_ms: 600, cpu_ms: 500, peak_mem_kb: 51200 }],
      cold_start: false,
    };

    const summary = latencyBreakdown(run);
    expect(summary.hasProfile).toBe(true);
    expect(summary.totalMs).toBe(1000);
    expect(summary.peakMemKb).toBe(51200);
    expect(summary.perPage[0].coldStart).toBe(true);
    expect(summary.perPage[1].coldStart).toBe(false);
  });
});

describe('correctionAndReviewStats', () => {
  it('computes flagging, correction rejection reasons, and review workload', () => {
    const run = makeRun([
      [
        [
          ['a', 0.4],
          ['b', 0.5],
          ['c', 0.9],
          ['d', 0.95],
        ],
      ],
    ]);
    run.correction = {
      mode: 'constrained',
      preset: 'standard',
      provider: 'gemini',
      model: 'test-model',
      vision: false,
      pages: {},
      diffs: {},
      rejected_reasons: { out_of_scope: 2, empty: 1, zero_item: 0 },
      changed_words: 1,
      flagged_words: 2,
      reverted: 1,
      notes: [],
      seconds: 1.2,
      created_at: '2026-10-03T12:00:00Z',
    };
    run.review = {
      decisions: {},
      summary: { decided: 1, changed: 1, flagged: 2, flagged_decided: 1 },
      updated_at: '2026-10-03T12:05:00Z',
    };

    const stats = correctionAndReviewStats(run);
    expect(stats).toEqual({
      totalWords: 4,
      flaggedWords: 2,
      flaggedRate: 0.5,
      hasCorrection: true,
      changedWords: 1,
      revertedWords: 1,
      rejectedReasons: [
        ['out_of_scope', 2],
        ['empty', 1],
      ],
      hasReview: true,
      decidedWords: 1,
      reviewChanged: 1,
      flaggedDecided: 1,
      remainingFlagged: 1,
      reviewWorkloadPct: 25,
    });
  });

  it('handles empty runs without division by zero', () => {
    const run = makeRun([[]]);
    const stats = correctionAndReviewStats(run);
    expect(stats.totalWords).toBe(0);
    expect(stats.flaggedRate).toBe(0);
    expect(stats.reviewWorkloadPct).toBe(0);
    expect(stats.hasCorrection).toBe(false);
    expect(stats.hasReview).toBe(false);
  });
});

describe('perPageAnalysis', () => {
  it('computes per-page counts, null meanConf on empty pages, tables, and regions', () => {
    const run = makeRun([
      [
        [
          ['hello', 0.5],
          ['world', 0.9],
        ],
      ],
      [],
    ]);
    run.pages[0].timings_ms = { detect: 120, rover: 30 };
    run.pages[0].tables = [{ id: 't1' }];
    run.pages[0].structure = { regions: [{ id: 'r1' }, { id: 'r2' }] };
    run.pages[0].profile = { page_index: 0, total_ms: 150, peak_mem_kb: 10240, stages: [], cold_start: false };

    const rows = perPageAnalysis(run);
    expect(rows[0]).toEqual({
      index: 0,
      lines: 1,
      words: 2,
      flagged: 1,
      flaggedRate: 0.5,
      meanConf: 0.7,
      totalMs: 150,
      peakMemKb: 10240,
      tableCount: 1,
      regionCount: 2,
      detector: 'test',
    });
    expect(rows[1].meanConf).toBeNull();
    expect(rows[1].flaggedRate).toBe(0);
    expect(rows[1].peakMemKb).toBeNull();
  });

  it('divides meanConf by finite confidence count and returns null when none are finite', () => {
    const run = makeRun([
      [
        [
          ['a', 0.4],
          ['b', Number.NaN],
          ['c', 0.8],
        ],
      ],
      [
        [
          ['x', Number.NaN],
          ['y', Number.POSITIVE_INFINITY],
        ],
      ],
    ]);
    const rows = perPageAnalysis(run);
    expect(rows[0].words).toBe(3);
    expect(rows[0].meanConf).toBeCloseTo(0.6, 6);
    expect(rows[1].words).toBe(2);
    expect(rows[1].meanConf).toBeNull();
  });
});

describe('buildNamedExperiments', () => {
  const sampleEval: EvalResults = {
    version: '3.1.0',
    generated: '2026-12-01',
    machine: 'CPU',
    datasets: {
      iam: {
        items: 100,
        systems: {
          paddle: { cer: 0.09, wer: 0.34, cer_norm: 0.07, wer_norm: 0.28, ref_chars: 1000, ref_words: 200, items: 100 },
          tesseract: { cer: 0.4, wer: 0.8, cer_norm: 0.38, wer_norm: 0.75, ref_chars: 1000, ref_words: 200, items: 100 },
          rover: { cer: 0.08, wer: 0.3, cer_norm: 0.06, wer_norm: 0.22, ref_chars: 1000, ref_words: 200, items: 100 },
          rover_equal: { cer: 0.11, wer: 0.35, cer_norm: 0.09, wer_norm: 0.25, ref_chars: 1000, ref_words: 200, items: 100 },
          rover_no_lexicon: { cer: 0.095, wer: 0.33, cer_norm: 0.08, wer_norm: 0.26, ref_chars: 1000, ref_words: 200, items: 100 },
        },
        preprocess_off: {
          rover: { cer: 0.085, wer: 0.31, cer_norm: 0.065, wer_norm: 0.23, ref_chars: 1000, ref_words: 200, items: 100 },
        },
        weight_search: {
          dev_items: 50,
          test_items: 50,
          weights: { paddle: 1, tesseract: 0.2 },
          test_tuned: { cer: 0.075, wer: 0.29, cer_norm: 0.06, wer_norm: 0.21, ref_chars: 500, ref_words: 100, items: 50 },
          test_default: { cer: 0.08, wer: 0.3, cer_norm: 0.06, wer_norm: 0.22, ref_chars: 500, ref_words: 100, items: 50 },
          test_paddle: { cer: 0.09, wer: 0.34, cer_norm: 0.07, wer_norm: 0.28, ref_chars: 500, ref_words: 100, items: 50 },
        },
        llm: {
          constrained: {
            cer: 0.072,
            wer: 0.28,
            cer_norm: 0.058,
            wer_norm: 0.2,
            ref_chars: 1000,
            ref_words: 200,
            items: 100,
            failures: 2,
            model: 'gemini-test',
          },
        },
      },
    },
  };

  it('maps real measured entries and appends explicitly unmeasured research configs', () => {
    const rows = buildNamedExperiments(sampleEval, 'iam');
    const measured = rows.filter((r) => r.measured);
    const unmeasured = rows.filter((r) => !r.measured);

    expect(measured.map((r) => r.id)).toEqual([
      'best_single',
      'rover',
      'rover_equal',
      'rover_no_lexicon',
      'rover_preprocess_off',
      'weight_tuned',
      'llm_constrained',
    ]);
    expect(measured[0].cer).toBe(0.09);
    expect(measured[5].items).toBe(50);
    expect(measured[5].note).toContain('50 dev items');
    expect(measured[6].note).toContain('2 failed items');

    expect(unmeasured.map((r) => r.name)).toEqual([
      'Adaptive ROVER',
      'Adaptive ROVER + preprocessing',
      'Adaptive ROVER + LLM',
      'Adaptive ROVER + selective VLM',
    ]);
    for (const r of unmeasured) {
      expect(r.cer).toBeNull();
      expect(r.wer).toBeNull();
      expect(r.cerNorm).toBeNull();
      expect(r.werNorm).toBeNull();
      expect(r.items).toBeNull();
      expect(r.note).toBe('Not yet benchmarked in eval/results.json');
    }
  });

  it('does not duplicate unmeasured configs once recorded and handles null evalData', () => {
    const withAdaptive: EvalResults = {
      ...sampleEval,
      datasets: {
        iam: {
          ...sampleEval.datasets.iam,
          systems: {
            ...sampleEval.datasets.iam.systems,
            adaptive_rover: { cer: 0.07, wer: 0.25, cer_norm: 0.05, wer_norm: 0.18, ref_chars: 1000, ref_words: 200, items: 100 },
          },
        },
      },
    };
    const rows = buildNamedExperiments(withAdaptive, 'iam');
    expect(rows.some((r) => !r.measured && r.name === 'Adaptive ROVER')).toBe(false);
    const adaptiveMeasured = rows.find((r) => r.id === 'adaptive_rover');
    expect(adaptiveMeasured).toMatchObject({
      id: 'adaptive_rover',
      name: 'Adaptive ROVER',
      category: 'research',
      measured: true,
      cer: 0.07,
      wer: 0.25,
      cerNorm: 0.05,
      werNorm: 0.18,
      items: 100,
    });

    const emptyRows = buildNamedExperiments(null, 'iam');
    expect(emptyRows).toHaveLength(4);
    expect(emptyRows.every((r) => !r.measured && r.cer === null)).toBe(true);
  });

  it('emits measured rows for all adaptive research configs recorded in d.systems', () => {
    const withAll: EvalResults = {
      ...sampleEval,
      datasets: {
        iam: {
          ...sampleEval.datasets.iam,
          systems: {
            ...sampleEval.datasets.iam.systems,
            adaptive_rover: { cer: 0.07, wer: 0.25, cer_norm: 0.05, wer_norm: 0.18, ref_chars: 1000, ref_words: 200, items: 100 },
            adaptive_rover_preprocessing: { cer: 0.068, wer: 0.24, cer_norm: 0.049, wer_norm: 0.17, ref_chars: 1000, ref_words: 200, items: 100 },
            adaptive_rover_llm: { cer: 0.065, wer: 0.23, cer_norm: 0.047, wer_norm: 0.16, ref_chars: 1000, ref_words: 200, items: 100 },
            adaptive_rover_vlm: { cer: 0.062, wer: 0.22, cer_norm: 0.045, wer_norm: 0.15, ref_chars: 1000, ref_words: 200, items: 100 },
          },
        },
      },
    };
    const rows = buildNamedExperiments(withAll, 'iam');
    expect(rows.filter((r) => !r.measured)).toHaveLength(0);
    for (const id of ['adaptive_rover', 'adaptive_rover_preprocess', 'adaptive_rover_llm', 'adaptive_rover_vlm']) {
      expect(rows.find((r) => r.id === id)?.measured).toBe(true);
    }
  });
});

describe('formatBytesKb', () => {
  it('formats null, KB, MB, and GB values safely', () => {
    expect(formatBytesKb(null)).toBe('—');
    expect(formatBytesKb(-5)).toBe('—');
    expect(formatBytesKb(Number.NaN)).toBe('—');
    expect(formatBytesKb(512.4)).toBe('512 KB');
    expect(formatBytesKb(1024 * 142.3)).toBe('142.3 MB');
    expect(formatBytesKb(1024 * 1024 * 2.5)).toBe('2.50 GB');
  });
});
