import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { adoptWeights, defaults, load, toOptions, type StudioSettings } from './settings';

const KEY = 'dd-studio-settings';
const V3 = { paddle: 0.5, crnn: 0.9, tesseract: 0, easyocr: 0 };

describe('SC-011-03: the studio leaves the default weights to the backend', () => {
  const store = new Map<string, string>();

  beforeEach(() => {
    store.clear();
    vi.stubGlobal('localStorage', {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => void store.set(k, v),
    });
  });
  afterEach(() => vi.unstubAllGlobals());

  it('sends weights only when the reader changed them', () => {
    expect(toOptions(defaults())).not.toHaveProperty('weights');
    const custom = { ...defaults(), weights: { ...V3, crnn: 1.5 }, custom_weights: { crnn: 1.5 } };
    expect(toOptions(custom).weights).toEqual({ crnn: 1.5 });
  });

  it('drops weights stored before they were marked as chosen, and keeps the other settings', () => {
    const old: Partial<StudioSettings> = {
      ...defaults(),
      bypass_cache: true,
      weights: { paddle: 1, crnn: 0.7, tesseract: 0, easyocr: 0 },
    };
    delete old.custom_weights;
    store.set(KEY, JSON.stringify(old));
    const s = load();
    expect(s?.bypass_cache).toBe(true);
    expect(s?.weights).toEqual(defaults().weights);
    expect(toOptions(s!)).not.toHaveProperty('weights');
  });

  it('keeps chosen weights across a reload and a health update', () => {
    store.set(KEY, JSON.stringify({ ...defaults(), custom_weights: { crnn: 1.5 } }));
    const s = load()!;
    expect(adoptWeights(s, V3).weights).toEqual({ ...V3, crnn: 1.5 });
    expect(toOptions(s).weights).toEqual({ crnn: 1.5 });
  });

  it('shows the backend defaults when they change after the model has loaded', () => {
    const s = adoptWeights(defaults(), V3);
    expect(s.weights).toEqual(V3);
    expect(adoptWeights(s, V3)).toBe(s);
  });
});

describe('SC-016-03 / SC-016-05: table extraction and English dictionary settings', () => {
  const SCENARIO = 'SC-016-05';
  const store = new Map<string, string>();

  beforeEach(() => {
    store.clear();
    vi.stubGlobal('localStorage', {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => void store.set(k, v),
    });
  });
  afterEach(() => vi.unstubAllGlobals());

  it(`defaults detect_tables=true and dictionary_postprocess=false (${SCENARIO})`, () => {
    const d = defaults();
    expect(d.detect_tables).toBe(true);
    expect(d.dictionary_postprocess).toBe(false);
    expect(d.dictionary_scope).toBe('uncertain');
    const opts = toOptions(d);
    expect(opts.detect_tables).toBe(true);
    expect(opts).not.toHaveProperty('dictionary_postprocess');
  });

  it('sends dictionary_postprocess and dictionary_scope when enabled and preserves across reload', () => {
    const next = { ...defaults(), dictionary_postprocess: true, dictionary_scope: 'all' as const, detect_tables: false };
    store.set(KEY, JSON.stringify(next));
    const loaded = load()!;
    expect(loaded.dictionary_postprocess).toBe(true);
    expect(loaded.dictionary_scope).toBe('all');
    expect(loaded.detect_tables).toBe(false);
    const opts = toOptions(loaded);
    expect(opts.dictionary_postprocess).toBe(true);
    expect(opts.dictionary_scope).toBe('all');
    expect(opts).not.toHaveProperty('detect_tables');
  });
});

describe('SC-018-01 / SC-018-03: Wave A speed & routing controls', () => {
  const store = new Map<string, string>();

  beforeEach(() => {
    store.clear();
    vi.stubGlobal('localStorage', {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => void store.set(k, v),
    });
  });
  afterEach(() => vi.unstubAllGlobals());

  it('defaults routing_mode=all and page_workers=1 and omits both from toOptions()', () => {
    const d = defaults();
    expect(d.routing_mode).toBe('all');
    expect(d.page_workers).toBe(1);
    const opts = toOptions(d);
    expect(opts).not.toHaveProperty('routing_mode');
    expect(opts).not.toHaveProperty('page_workers');
  });

  it('persists cascade routing and parallel pages across reload and emits them in toOptions()', () => {
    store.set(KEY, JSON.stringify({ ...defaults(), routing_mode: 'cascade', page_workers: 2 }));
    const loaded = load()!;
    expect(loaded.routing_mode).toBe('cascade');
    expect(loaded.page_workers).toBe(2);
    const opts = toOptions(loaded);
    expect(opts.routing_mode).toBe('cascade');
    expect(opts.page_workers).toBe(2);
  });

  it('sanitizes invalid persisted routing_mode and page_workers values', () => {
    store.set(KEY, JSON.stringify({ ...defaults(), routing_mode: 'invalid', page_workers: 99 }));
    const loaded = load()!;
    expect(loaded.routing_mode).toBe('all');
    expect(loaded.page_workers).toBe(1);
  });
});
