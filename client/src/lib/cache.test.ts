import { describe, expect, it } from 'vitest';
import type { CacheStatsResponse } from '../api/types';
import { formatCacheSummary, formatHitRate } from './cache';

const sampleStats: CacheStatsResponse = {
  enabled: true,
  db_path: '/data/cache.sqlite',
  entries: 12,
  size_bytes: 2_097_152,
  size_mb: 2.0,
  max_mb: 256,
  ttl_days: 30,
  hit_rate: 0.75,
  tier1_hits: 5,
  tier1_misses: 2,
  tier2_hits: 3,
  tier2_rejects: 1,
  tier3_hits: 4,
  tier3_misses: 1,
  saved_ms: 4230.6,
};

describe('cache helpers', () => {
  it('formats hit rates into compact percentages', () => {
    expect(formatHitRate(0)).toBe('0%');
    expect(formatHitRate(-0.2)).toBe('0%');
    expect(formatHitRate(Number.NaN)).toBe('0%');
    expect(formatHitRate(0.054)).toBe('5.4%');
    expect(formatHitRate(0.75)).toBe('75%');
    expect(formatHitRate(1.2)).toBe('100%');
  });

  it('formats cache summary with entries, size, hit rate, and saved time', () => {
    expect(formatCacheSummary(sampleStats)).toBe('12 entries · 2.00 MB · 75% hit · 4231 ms saved');
    expect(formatCacheSummary({ ...sampleStats, entries: 1, size_mb: 0.126, hit_rate: 0.05, saved_ms: 0 })).toBe(
      '1 entry · 0.13 MB · 5% hit · 0 ms saved',
    );
  });

  it('handles disabled cache and non-finite numbers gracefully', () => {
    expect(formatCacheSummary({ ...sampleStats, enabled: false })).toBe('Cache disabled on server');
    expect(
      formatCacheSummary({
        ...sampleStats,
        entries: 0,
        size_mb: Number.NaN,
        hit_rate: Number.NaN,
        saved_ms: Number.NEGATIVE_INFINITY,
      }),
    ).toBe('0 entries · 0.00 MB · 0% hit · 0 ms saved');
  });
});
