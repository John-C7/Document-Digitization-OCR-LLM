// Small formatting helpers. Rates are fractions (0.0912) and shown as percentages.

export type ConfBin = 'low' | 'mid' | 'high';

/** The three confidence bins of the spec: < 0.6, 0.6–0.8, > 0.8. */
export function confBin(conf: number): ConfBin {
  if (conf < 0.6) return 'low';
  if (conf <= 0.8) return 'mid';
  return 'high';
}

export const confClass = (conf: number) => `c-${confBin(conf)}`;

export function pct(x: number | null | undefined, digits = 1): string {
  if (x == null || Number.isNaN(x)) return '–';
  return (x * 100).toFixed(digits);
}

export function pctSigned(x: number, digits = 1): string {
  const v = x * 100;
  const s = v.toFixed(digits);
  if (Number(s) === 0) return (0).toFixed(digits);
  return v > 0 ? `+${s}` : `−${s.replace('-', '')}`;
}

export function ms(x: number | null | undefined): string {
  if (x == null) return '–';
  if (x >= 10_000) return `${(x / 1000).toFixed(1)} s`;
  if (x >= 1000) return `${(x / 1000).toFixed(2)} s`;
  return `${Math.round(x)} ms`;
}

export function dateTime(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, { year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
}

export function bytes(n: number): string {
  if (n >= 1024 * 1024) return `${(n / 1024 / 1024).toFixed(1)} MB`;
  if (n >= 1024) return `${Math.round(n / 1024)} KB`;
  return `${n} B`;
}

/** Human-readable label for a pipeline timing stage key. */
export function stageName(key: string, labels?: (engine: string) => string): string {
  if (key === 'preprocess') return 'Preprocess';
  if (key === 'detect') return 'Detect lines';
  if (key === 'rover') return 'ROVER vote';
  if (key === 'tables') return 'Detect tables';
  if (key === 'structure' || key === 'layout') return 'Layout structure';
  if (key === 'calibrate') return 'Calibrate confidence';
  if (key.startsWith('read:')) {
    const eng = key.slice(5);
    return `Read: ${labels ? labels(eng) : eng}`;
  }
  return key;
}

export async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    // Fallback for non-secure contexts (e.g. a LAN address in a lab)
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand('copy');
    ta.remove();
    return ok;
  }
}
