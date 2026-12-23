// Pipeline settings: persisted in localStorage and sent as `options` on each run.
// (The Gemini key is deliberately not part of this: it lives in component state only.)
import { useCallback, useEffect, useState } from 'react';
import type { EngineName, RunOptions } from '../api/types';
import { ENGINES } from '../lib/engines';

export interface StudioSettings {
  preprocess: RunOptions['preprocess'];
  enabled: Record<EngineName, boolean>;
  weights: Record<EngineName, number>;
  run_zero_weight?: boolean;
  coherence_rescore: boolean;
  coherence_backend: 'ngram' | 'mlm_onnx';
  coherence_lambda: number;
  coherence_lock_threshold: number;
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
    run_zero_weight: false,
    coherence_rescore: false,
    coherence_backend: 'ngram',
    coherence_lambda: 0.35,
    coherence_lock_threshold: 0.85,
    bypass_cache: false,
  };
}

function load(): StudioSettings | null {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return null;
    const s = JSON.parse(raw) as Partial<StudioSettings>;
    const d = defaults();
    const backend = s.coherence_backend === 'mlm_onnx' || s.coherence_backend === 'ngram'
      ? s.coherence_backend
      : d.coherence_backend;
    return {
      preprocess: { ...d.preprocess, ...s.preprocess },
      enabled: { ...d.enabled, ...s.enabled },
      weights: { ...d.weights, ...s.weights },
      run_zero_weight: s.run_zero_weight ?? d.run_zero_weight,
      coherence_rescore: typeof s.coherence_rescore === 'boolean' ? s.coherence_rescore : d.coherence_rescore,
      coherence_backend: backend,
      coherence_lambda: typeof s.coherence_lambda === 'number' && Number.isFinite(s.coherence_lambda)
        ? Math.min(5, Math.max(0, s.coherence_lambda))
        : d.coherence_lambda,
      coherence_lock_threshold:
        typeof s.coherence_lock_threshold === 'number' && Number.isFinite(s.coherence_lock_threshold)
          ? Math.min(1, Math.max(0, s.coherence_lock_threshold))
          : d.coherence_lock_threshold,
      bypass_cache: typeof s.bypass_cache === 'boolean' ? s.bypass_cache : d.bypass_cache,
    };
  } catch {
    return null;
  }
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

  /** Adopt the backend's default weights if the reader never changed anything. */
  const adoptDefaults = useCallback(
    (weights: Partial<Record<EngineName, number>>) => {
      if (!touched) setSettings(defaults(weights));
    },
    [touched],
  );

  return { settings, update, adoptDefaults };
}

export function toOptions(s: StudioSettings): RunOptions {
  const engines = ENGINES.filter((e) => s.enabled[e]);
  const opts: RunOptions = {
    preprocess: s.preprocess,
    engines,
    weights: Object.fromEntries(engines.map((e) => [e, s.weights[e]])),
    run_zero_weight: Boolean(s.run_zero_weight),
  };
  if (s.coherence_rescore) {
    opts.coherence_rescore = true;
    opts.coherence_backend = s.coherence_backend;
    opts.coherence_lambda = s.coherence_lambda;
    opts.coherence_lock_threshold = s.coherence_lock_threshold;
  }
  if (s.bypass_cache) {
    opts.bypass_cache = true;
  }
  return opts;
}
