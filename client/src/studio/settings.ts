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
  };
}

function load(): StudioSettings | null {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return null;
    const s = JSON.parse(raw) as Partial<StudioSettings>;
    const d = defaults();
    return {
      preprocess: { ...d.preprocess, ...s.preprocess },
      enabled: { ...d.enabled, ...s.enabled },
      weights: { ...d.weights, ...s.weights },
      run_zero_weight: s.run_zero_weight ?? d.run_zero_weight,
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
  return {
    preprocess: s.preprocess,
    engines,
    weights: Object.fromEntries(engines.map((e) => [e, s.weights[e]])),
    run_zero_weight: Boolean(s.run_zero_weight),
  };
}
