// Pipeline settings: persisted in localStorage and sent as `options` on each run.
// (The Gemini key is deliberately not part of this: it lives in component state only.)
import { useCallback, useEffect, useState } from 'react';
import type { EngineName, RunOptions, RunRequestOptions } from '../api/types';
import { ENGINES } from '../lib/engines';

export interface StudioSettings {
  preprocess: RunOptions['preprocess'];
  enabled: Record<EngineName, boolean>;
  weights: Record<EngineName, number>;
  /** The weights the reader moved. The backend picks the others for the CRNN it loaded. */
  custom_weights: Partial<Record<EngineName, number>>;
  run_zero_weight?: boolean;
  routing_mode: 'all' | 'cascade';
  page_workers: 1 | 2;
  coherence_rescore: boolean;
  coherence_backend: 'ngram' | 'mlm_onnx';
  coherence_lambda: number;
  coherence_lock_threshold: number;
  detect_tables: boolean;
  dictionary_postprocess: boolean;
  dictionary_scope: 'uncertain' | 'all';
  bypass_cache: boolean;
}

const KEY = 'dd-studio-settings';

// Used until /api/health answers; the backend's defaults replace them on "Reset to defaults".
export const FALLBACK_WEIGHTS: Record<EngineName, number> = { paddle: 1, crnn: 0.59, tesseract: 0, easyocr: 0 };

export function defaults(weights: Partial<Record<EngineName, number>> = FALLBACK_WEIGHTS): StudioSettings {
  return {
    preprocess: { deskew: true, normalize_illumination: true, binarization: 'sauvola' },
    enabled: { paddle: true, crnn: true, tesseract: true, easyocr: true },
    weights: { ...FALLBACK_WEIGHTS, ...weights },
    custom_weights: {},
    run_zero_weight: false,
    routing_mode: 'all',
    page_workers: 1,
    coherence_rescore: false,
    coherence_backend: 'ngram',
    coherence_lambda: 0.35,
    coherence_lock_threshold: 0.85,
    detect_tables: true,
    dictionary_postprocess: false,
    dictionary_scope: 'uncertain',
    bypass_cache: false,
  };
}

export function load(): StudioSettings | null {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return null;
    const s = JSON.parse(raw) as Partial<StudioSettings>;
    const d = defaults();
    const backend = s.coherence_backend === 'mlm_onnx' || s.coherence_backend === 'ngram'
      ? s.coherence_backend
      : d.coherence_backend;
    const dictScope = s.dictionary_scope === 'all' || s.dictionary_scope === 'uncertain'
      ? s.dictionary_scope
      : d.dictionary_scope;
    const routingMode = s.routing_mode === 'cascade' || s.routing_mode === 'all'
      ? s.routing_mode
      : d.routing_mode;
    const pageWorkers: 1 | 2 = s.page_workers === 2 ? 2 : 1;
    return {
      preprocess: { ...d.preprocess, ...s.preprocess },
      enabled: { ...d.enabled, ...s.enabled },
      // Settings saved before `custom_weights` existed stored the defaults of that day: drop them.
      weights: { ...d.weights, ...s.custom_weights },
      custom_weights: { ...s.custom_weights },
      run_zero_weight: s.run_zero_weight ?? d.run_zero_weight,
      routing_mode: routingMode,
      page_workers: pageWorkers,
      coherence_rescore: typeof s.coherence_rescore === 'boolean' ? s.coherence_rescore : d.coherence_rescore,
      coherence_backend: backend,
      coherence_lambda: typeof s.coherence_lambda === 'number' && Number.isFinite(s.coherence_lambda)
        ? Math.min(5, Math.max(0, s.coherence_lambda))
        : d.coherence_lambda,
      coherence_lock_threshold:
        typeof s.coherence_lock_threshold === 'number' && Number.isFinite(s.coherence_lock_threshold)
          ? Math.min(1, Math.max(0, s.coherence_lock_threshold))
          : d.coherence_lock_threshold,
      detect_tables: typeof s.detect_tables === 'boolean' ? s.detect_tables : d.detect_tables,
      dictionary_postprocess:
        typeof s.dictionary_postprocess === 'boolean' ? s.dictionary_postprocess : d.dictionary_postprocess,
      dictionary_scope: dictScope,
      bypass_cache: typeof s.bypass_cache === 'boolean' ? s.bypass_cache : d.bypass_cache,
    };
  } catch {
    return null;
  }
}

export function adoptWeights(s: StudioSettings, weights: Partial<Record<EngineName, number>>): StudioSettings {
  const next = { ...FALLBACK_WEIGHTS, ...weights, ...s.custom_weights };
  return ENGINES.every((e) => s.weights[e] === next[e]) ? s : { ...s, weights: next };
}

export function useStudioSettings() {
  const [stored] = useState(load);
  const [settings, setSettings] = useState<StudioSettings>(() => stored ?? defaults());
  const [touched, setTouched] = useState(stored != null);

  useEffect(() => {
    if (!touched) return;
    try {
      localStorage.setItem(KEY, JSON.stringify(settings));
    } catch {
      // storage unavailable: settings last for this visit
    }
  }, [settings, touched]);

  const update = useCallback((fn: (s: StudioSettings) => StudioSettings) => {
    setTouched(true);
    setSettings(fn);
  }, []);

  /** Show the backend's default weights for the engines whose weight the reader has not moved. */
  const adoptDefaults = useCallback(
    (weights: Partial<Record<EngineName, number>>) => {
      setSettings((s) => adoptWeights(s, weights));
    },
    [],
  );

  return { settings, update, adoptDefaults };
}

export function toOptions(s: StudioSettings): RunRequestOptions {
  const engines = ENGINES.filter((e) => s.enabled[e]);
  const opts: RunRequestOptions = {
    preprocess: s.preprocess,
    engines,
    run_zero_weight: Boolean(s.run_zero_weight),
  };
  const moved = engines.filter((e) => s.custom_weights[e] !== undefined);
  if (moved.length) opts.weights = Object.fromEntries(moved.map((e) => [e, s.custom_weights[e]]));
  if (s.routing_mode === 'cascade') {
    opts.routing_mode = 'cascade';
  }
  if (s.page_workers === 2) {
    opts.page_workers = 2;
  }
  if (s.detect_tables) {
    opts.detect_tables = true;
  }
  if (s.coherence_rescore) {
    opts.coherence_rescore = true;
    opts.coherence_backend = s.coherence_backend;
    opts.coherence_lambda = s.coherence_lambda;
    opts.coherence_lock_threshold = s.coherence_lock_threshold;
  }
  if (s.dictionary_postprocess) {
    opts.dictionary_postprocess = true;
    opts.dictionary_scope = s.dictionary_scope;
  }
  if (s.bypass_cache) {
    opts.bypass_cache = true;
  }
  return opts;
}
