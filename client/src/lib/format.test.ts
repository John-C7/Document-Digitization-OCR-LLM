import { describe, expect, it } from 'vitest';
import { bytes, confBin, confClass, ms, pct, pctSigned, stageName } from './format';

describe('format helpers', () => {
  it('classifies confidence bins consistently', () => {
    expect(confBin(0.0)).toBe('low');
    expect(confBin(0.599)).toBe('low');
    expect(confBin(0.6)).toBe('mid');
    expect(confBin(0.8)).toBe('mid');
    expect(confBin(0.801)).toBe('high');
    expect(confClass(0.45)).toBe('c-low');
    expect(confClass(0.7)).toBe('c-mid');
    expect(confClass(0.95)).toBe('c-high');
  });

  it('formats percentages and signed deltas safely', () => {
    expect(pct(0.2345)).toBe('23.4');
    expect(pct(null)).toBe('–');
    expect(pct(Number.NaN)).toBe('–');
    expect(pctSigned(0.024)).toBe('+2.4');
    expect(pctSigned(-0.015)).toBe('−1.5');
    expect(pctSigned(-0.0001)).toBe('0.0');
  });

  it('formats durations and byte sizes', () => {
    expect(ms(42)).toBe('42 ms');
    expect(ms(1250)).toBe('1.25 s');
    expect(ms(14320)).toBe('14.3 s');
    expect(ms(undefined)).toBe('–');
    expect(bytes(512)).toBe('512 B');
    expect(bytes(2048)).toBe('2 KB');
    expect(bytes(2 * 1024 * 1024)).toBe('2.0 MB');
  });

  it('formats pipeline stage names including engine readers and tables', () => {
    expect(stageName('preprocess')).toBe('Preprocess');
    expect(stageName('detect')).toBe('Detect lines');
    expect(stageName('rover')).toBe('ROVER vote');
    expect(stageName('tables')).toBe('Detect tables');
    expect(stageName('structure')).toBe('Layout structure');
    expect(stageName('calibrate')).toBe('Calibrate confidence');
    expect(stageName('read:crnn', (e) => (e === 'crnn' ? 'Custom CRNN-CTC' : e))).toBe('Read: Custom CRNN-CTC');
    expect(stageName('custom_step')).toBe('custom_step');
  });
});
