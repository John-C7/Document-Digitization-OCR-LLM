import type { CacheStatsResponse } from '../api/types';

/** Format a 0..1 cache hit rate ratio as a compact percentage string. */
export function formatHitRate(hitRate: number): string {
  if (!Number.isFinite(hitRate) || hitRate <= 0) return '0%';
  const pct = Math.min(100, hitRate * 100);
  return pct >= 10 || Number.isInteger(pct) ? `${Math.round(pct)}%` : `${pct.toFixed(1)}%`;
}

/** Format a concise single-line summary of live local scan cache statistics. */
export function formatCacheSummary(stats: CacheStatsResponse): string {
  if (!stats.enabled) return 'Cache disabled on server';
  const entryLabel = stats.entries === 1 ? '1 entry' : `${stats.entries} entries`;
  const sizeMb = Number.isFinite(stats.size_mb) ? Math.max(0, stats.size_mb).toFixed(2) : '0.00';
  const hitRate = formatHitRate(stats.hit_rate);
  const savedMs = Number.isFinite(stats.saved_ms) ? Math.max(0, Math.round(stats.saved_ms)) : 0;
  return `${entryLabel} · ${sizeMb} MB · ${hitRate} hit · ${savedMs} ms saved`;
}
