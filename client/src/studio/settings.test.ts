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
