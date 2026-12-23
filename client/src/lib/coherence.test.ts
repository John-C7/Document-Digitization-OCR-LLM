import { describe, expect, it } from 'vitest';
import type { CoherenceEdit } from '../api/types';
import { coherenceKey, formatCoherenceTooltip, indexCoherenceEdits, isCoherenceEditActive } from './coherence';

const sampleEdit: CoherenceEdit = {
  line_id: 3,
  word_idx: 7,
  original: 'rnornmg',
  replacement: 'morning',
  candidates_scored: 4,
  ocr_score: -0.62,
  lm_score: -1.14,
  margin: 0.84,
  backend: 'ngram',
  reason: 'bigram context',
};

describe('coherence helpers', () => {
  it('builds stable line:word keys', () => {
    expect(coherenceKey(3, 7)).toBe('3:7');
    expect(coherenceKey(0, 0)).toBe('0:0');
  });

  it('indexes coherence edits safely for missing or empty input', () => {
    expect(indexCoherenceEdits(undefined).size).toBe(0);
    expect(indexCoherenceEdits(null).size).toBe(0);
    expect(indexCoherenceEdits([]).size).toBe(0);

    const indexed = indexCoherenceEdits([sampleEdit]);
    expect(indexed.size).toBe(1);
    expect(indexed.get('3:7')).toEqual(sampleEdit);
    expect(indexed.get('3:8')).toBeUndefined();
  });

  it('keeps the latest entry when duplicate coordinates exist', () => {
    const later: CoherenceEdit = { ...sampleEdit, replacement: 'evening', margin: 1.05 };
    const indexed = indexCoherenceEdits([sampleEdit, later]);
    expect(indexed.get('3:7')?.replacement).toBe('evening');
  });

  it('formats provenance tooltips with backend, diff, margin, and optional reason', () => {
    expect(formatCoherenceTooltip(sampleEdit)).toBe(
      'Coherence (ngram): rnornmg → morning · margin +0.84 · bigram context',
    );
    expect(
      formatCoherenceTooltip({
        ...sampleEdit,
        backend: 'mlm_onnx',
        margin: -0.123,
        reason: '',
      }),
    ).toBe('Coherence (mlm_onnx): rnornmg → morning · margin -0.12');
  });

  it('handles non-finite margins gracefully', () => {
    expect(formatCoherenceTooltip({ ...sampleEdit, margin: Number.NaN, reason: '' })).toBe(
      'Coherence (ngram): rnornmg → morning · margin –',
    );
  });

  it('activates coherence badges only when the displayed text matches in Final view', () => {
    expect(isCoherenceEditActive(undefined, 'morning', false)).toBe(false);
    expect(isCoherenceEditActive(sampleEdit, 'morning', false)).toBe(true);
    expect(isCoherenceEditActive(sampleEdit, 'rnornmg', false)).toBe(true);
    expect(isCoherenceEditActive(sampleEdit, 'morning', true)).toBe(true);
    expect(isCoherenceEditActive(sampleEdit, 'evening', true)).toBe(false);
    expect(isCoherenceEditActive(sampleEdit, 'rnornmg', true)).toBe(false);
  });
});
