import { useCallback, useEffect, useState } from 'react';
import { RotateCcw, Trash2 } from 'lucide-react';
import { api } from '../api/client';
import type { CacheStatsResponse, EngineName, EngineStatus, Health } from '../api/types';
import { formatCacheSummary } from '../lib/cache';
import { ENGINES, engineClass, engineLabel } from '../lib/engines';
import { defaults, type StudioSettings } from './settings';

interface Props {
  settings: StudioSettings;
  update: (fn: (s: StudioSettings) => StudioSettings) => void;
  health: Health | null;
  groundTruth: string;
  onGroundTruth: (v: string) => void;
  gtFromSample: boolean;
  disabled?: boolean;
}

const STATE_TEXT: Record<EngineStatus['state'], string> = {
  ready: 'Ready',
  loading: 'Loading',
  idle: 'Loads on first use',
  unavailable: 'Unavailable',
};

function StatusDot({ status }: { status: EngineStatus | undefined }) {
  const state = status?.state ?? 'idle';
  const text = status
    ? state === 'unavailable'
      ? `Unavailable: ${status.error ?? 'unknown reason'}`
      : `${STATE_TEXT[state]}${status.version ? ` · ${status.version}` : ''}${status.model ? ` · ${status.model}` : ''}`
    : 'Status unknown (backend not reachable)';
  return (
    <span className={`status-dot s-${state}`} title={text} role="img" aria-label={text}>
      {state === 'loading' && <span className="status-pulse" aria-hidden />}
    </span>
  );
}

export function SettingsPanel({ settings, update, health, groundTruth, onGroundTruth, gtFromSample, disabled }: Props) {
  const status = (e: EngineName) => health?.engines.find((x) => x.name === e);
  const pre = settings.preprocess;
  const setPre = (p: Partial<StudioSettings['preprocess']>) => update((s) => ({ ...s, preprocess: { ...s.preprocess, ...p } }));

  const [cacheStats, setCacheStats] = useState<CacheStatsResponse | null>(null);
  const [cacheClearing, setCacheClearing] = useState(false);
  const [cacheError, setCacheError] = useState<string | null>(null);

  const refreshCacheStats = useCallback(async (signal?: AbortSignal) => {
    try {
      const next = await api.getCacheStats(signal);
      if (!signal?.aborted) setCacheStats(next);
    } catch {
      if (!signal?.aborted) setCacheStats(null);
    }
  }, []);

  useEffect(() => {
    const ctrl = new AbortController();
    api.getCacheStats(ctrl.signal).then(
      (next) => {
        if (!ctrl.signal.aborted) setCacheStats(next);
      },
      () => {
        if (!ctrl.signal.aborted) setCacheStats(null);
      },
    );
    return () => ctrl.abort();
  }, []);

  const handleClearCache = useCallback(async () => {
    setCacheClearing(true);
    setCacheError(null);
    try {
      await api.clearCache();
      await refreshCacheStats();
    } catch (ex) {
      setCacheError(ex instanceof Error ? ex.message : 'Failed to clear cache.');
      await refreshCacheStats();
    } finally {
      setCacheClearing(false);
    }
  }, [refreshCacheStats]);

  return (
    <>
      <section className="panel-section" aria-labelledby="h-pre">
        <h2 id="h-pre" className="panel-title">
          Preprocessing
        </h2>
        <label className="switch">
          <input type="checkbox" checked={pre.deskew} onChange={(e) => setPre({ deskew: e.target.checked })} disabled={disabled} />
          Deskew
        </label>
        <label className="switch">
          <input
            type="checkbox"
            checked={pre.normalize_illumination}
            onChange={(e) => setPre({ normalize_illumination: e.target.checked })}
            disabled={disabled}
          />
          Normalise illumination
        </label>
        <div className="field-row">
          <span className="field-label" id="bin-label">
            Binarisation
          </span>
          <div className="seg" role="radiogroup" aria-labelledby="bin-label">
            {(['sauvola', 'otsu'] as const).map((b) => (
              <button
                key={b}
                type="button"
                role="radio"
                aria-checked={pre.binarization === b}
                onClick={() => setPre({ binarization: b })}
                disabled={disabled}
              >
                {b === 'sauvola' ? 'Sauvola' : 'Otsu'}
              </button>
            ))}
          </div>
        </div>
      </section>

      <section className="panel-section" aria-labelledby="h-eng">
        <div className="panel-title-row">
          <h2 id="h-eng" className="panel-title">
            Engines
          </h2>
          <button
            type="button"
            className="btn btn-quiet btn-small"
            onClick={() => update(() => defaults(health?.default_weights))}
            disabled={disabled}
          >
            <RotateCcw aria-hidden /> Reset to defaults
          </button>
        </div>
        <ul className="engine-list">
          {ENGINES.map((e) => {
            const st = status(e);
            const on = settings.enabled[e];
            const w = settings.weights[e];
            const label = st?.label ?? engineLabel(e);
            return (
              <li key={e} className={`engine-row ${engineClass(e)}${on ? '' : ' off'}`}>
                <div className="engine-head">
                  <StatusDot status={st} />
                  <label className="switch engine-switch">
                    <span className="engine-name">{label}</span>
                    <input
                      type="checkbox"
                      checked={on}
                      onChange={(ev) => update((s) => ({ ...s, enabled: { ...s.enabled, [e]: ev.target.checked } }))}
                      disabled={disabled}
                    />
                  </label>
                </div>
                <div className="engine-weight">
                  <label htmlFor={`w-${e}`} className="field-label">
                    Weight
                  </label>
                  <input
                    id={`w-${e}`}
                    type="range"
                    min={0}
                    max={2}
                    step={0.05}
                    value={w}
                    disabled={disabled || !on}
                    aria-valuetext={
                      w === 0
                        ? settings.run_zero_weight
                          ? '0, reads with no vote'
                          : '0, skipped'
                        : w.toFixed(2)
                    }
                    aria-label={`${label} weight`}
                    onChange={(ev) => update((s) => ({
                        ...s,
                        weights: { ...s.weights, [e]: Number(ev.target.value) },
                        custom_weights: { ...s.custom_weights, [e]: Number(ev.target.value) },
                      }))}
                  />
                  <output htmlFor={`w-${e}`} className="weight-value num">
                    {w.toFixed(2)}
                  </output>
                </div>
                {on && w === 0 && (
                  <p className="hint">
                    {settings.run_zero_weight
                      ? 'Weight 0: reads and is shown, but has no vote.'
                      : 'Weight 0: skipped by default.'}
                  </p>
                )}
                {st?.state === 'unavailable' && <p className="hint engine-error">{st.error}</p>}
              </li>
            );
          })}
        </ul>
        <label className="switch">
          <span>Run weight-0 engines</span>
          <input
            type="checkbox"
            checked={Boolean(settings.run_zero_weight)}
            onChange={(ev) => update((s) => ({ ...s, run_zero_weight: ev.target.checked }))}
            disabled={disabled}
          />
        </label>
      </section>

      <section className="panel-section" aria-labelledby="h-speed">
        <h2 id="h-speed" className="panel-title">
          Speed &amp; routing
        </h2>
        <label className="switch">
          <span>Smart 3-way cascade routing</span>
          <input
            type="checkbox"
            checked={settings.routing_mode === 'cascade'}
            onChange={(ev) => update((s) => ({ ...s, routing_mode: ev.target.checked ? 'cascade' : 'all' }))}
            disabled={disabled}
          />
        </label>
        <div className="field-row">
          <span className="field-label" id="page-workers-label">
            Parallel pages
          </span>
          <div className="seg" role="radiogroup" aria-labelledby="page-workers-label">
            {([
              { value: 1 as const, label: '1' },
              { value: 2 as const, label: '2' },
            ]).map((opt) => (
              <button
                key={opt.value}
                type="button"
                role="radio"
                aria-checked={settings.page_workers === opt.value}
                onClick={() => update((s) => ({ ...s, page_workers: opt.value }))}
                disabled={disabled}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
        <p className="hint">
          Cascade routes printed vs handwritten lines visually and skips redundant second-engine reads on high-confidence lines (~35% faster, 0% HW misroutes). Parallel pages speeds up multi-page PDFs/batches (~2.3× warm throughput; uses extra RAM).
        </p>
      </section>

      <section className="panel-section" aria-labelledby="h-tables">
        <h2 id="h-tables" className="panel-title">
          Tables
        </h2>
        <label className="switch">
          <span>Extract &amp; preserve tables</span>
          <input
            type="checkbox"
            checked={settings.detect_tables}
            onChange={(ev) => update((s) => ({ ...s, detect_tables: ev.target.checked }))}
            disabled={disabled}
          />
        </label>
        <p className="hint">
          Detects bordered and aligned tables, runs cell-level OCR, and preserves grids in Transcript, Markdown, CSV, and PDF exports.
        </p>
      </section>

      <section className="panel-section" aria-labelledby="h-dict">
        <h2 id="h-dict" className="panel-title">
          English dictionary post-processing
        </h2>
        <label className="switch">
          <span>Correlate with English dictionary</span>
          <input
            type="checkbox"
            checked={settings.dictionary_postprocess}
            onChange={(ev) => update((s) => ({ ...s, dictionary_postprocess: ev.target.checked }))}
            disabled={disabled}
          />
        </label>
        {settings.dictionary_postprocess && (
          <div className="field-row">
            <span className="field-label" id="dict-scope-label">
              Scope
            </span>
            <div className="seg" role="radiogroup" aria-labelledby="dict-scope-label">
              {([
                { value: 'uncertain', label: 'Uncertain words' },
                { value: 'all', label: 'All words' },
              ] as const).map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  role="radio"
                  aria-checked={settings.dictionary_scope === opt.value}
                  onClick={() => update((s) => ({ ...s, dictionary_scope: opt.value }))}
                  disabled={disabled}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
        )}
        <p className="hint">
          Offline SymSpell + handwriting confusion matcher. Protects numbers, units (m/s), code identifiers, domains, and proper nouns.
        </p>
      </section>

      <section className="panel-section" aria-labelledby="h-coh">
        <h2 id="h-coh" className="panel-title">
          Line coherence rescorer
        </h2>
        <label className="switch">
          <span>Rescore flagged words</span>
          <input
            type="checkbox"
            checked={settings.coherence_rescore}
            onChange={(ev) => update((s) => ({ ...s, coherence_rescore: ev.target.checked }))}
            disabled={disabled}
          />
        </label>
        {settings.coherence_rescore && (
          <div className="field-row">
            <span className="field-label" id="coh-backend-label">
              Backend
            </span>
            <div className="seg" role="radiogroup" aria-labelledby="coh-backend-label">
              {([
                { value: 'ngram', label: 'N-gram' },
                { value: 'mlm_onnx', label: 'MLM (ONNX)' },
              ] as const).map((b) => (
                <button
                  key={b.value}
                  type="button"
                  role="radio"
                  aria-checked={settings.coherence_backend === b.value}
                  onClick={() => update((s) => ({ ...s, coherence_backend: b.value }))}
                  disabled={disabled}
                >
                  {b.label}
                </button>
              ))}
            </div>
          </div>
        )}
        <p className="hint">
          Runs offline on flagged words only, picking among existing OCR candidates using line context.
        </p>
      </section>

      <section className="panel-section" aria-labelledby="h-cache">
        <div className="panel-title-row">
          <h2 id="h-cache" className="panel-title">
            Local scan cache
          </h2>
          <button
            type="button"
            className="btn btn-quiet btn-small"
            onClick={() => void handleClearCache()}
            disabled={disabled || cacheClearing || !cacheStats?.enabled || cacheStats.entries === 0}
          >
            <Trash2 aria-hidden /> Clear cache
          </button>
        </div>
        <label className="switch">
          <span>Bypass cache</span>
          <input
            type="checkbox"
            checked={settings.bypass_cache}
            onChange={(ev) => update((s) => ({ ...s, bypass_cache: ev.target.checked }))}
            disabled={disabled}
          />
        </label>
        <p className="hint num">
          {cacheStats ? formatCacheSummary(cacheStats) : 'Forces fresh OCR when enabled. Live stats unavailable.'}
        </p>
        {cacheError && (
          <p className="hint engine-error" role="alert">
            {cacheError}
          </p>
        )}
      </section>

      <section className="panel-section" aria-labelledby="h-gt">
        <h2 id="h-gt" className="panel-title">
          Ground truth <span className="optional">optional</span>
        </h2>
        <textarea
          id="gt"
          aria-labelledby="h-gt"
          aria-describedby="gt-hint"
          rows={4}
          value={groundTruth}
          onChange={(e) => onGroundTruth(e.target.value)}
          placeholder="Paste the true text to get CER and WER for every engine."
          disabled={disabled}
          spellCheck={false}
        />
        <p id="gt-hint" className="hint">
          {gtFromSample ? 'Filled in from the sample’s transcript.' : 'Line breaks count as spaces when scoring.'}
        </p>
      </section>
    </>
  );
}
