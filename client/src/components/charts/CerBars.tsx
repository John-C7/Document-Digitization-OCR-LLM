import { engineClass } from '../../lib/engines';
import { pct } from '../../lib/format';
import { useWidth } from '../../lib/useWidth';

export interface BarRow {
  key: string;
  label: string;
  /** Raw CER (0..1+). */
  value: number;
  /** Normalised CER, drawn as a second, lighter bar. */
  norm?: number | null;
  /** Engine name for the bar colour; otherwise the ink colour (ROVER, corrected). */
  engine?: string;
  strong?: boolean;
}

interface Props {
  rows: BarRow[];
  title: string;
  /** Caption under the chart, for screen readers and sighted readers alike. */
  desc?: string;
}

/** Horizontal CER bars, drawn from data. Labels use theme tokens so both themes read. */
export function CerBars({ rows, title, desc }: Props) {
  const [ref, width] = useWidth<HTMLDivElement>(560);
  const hasNorm = rows.some((r) => r.norm != null);
  const labelW = Math.min(168, Math.max(96, width * 0.32));
  const valueW = 56;
  const plotW = Math.max(60, width - labelW - valueW);
  const rowH = hasNorm ? 34 : 26;
  const top = 6;
  const axisH = 24;
  const height = top + rows.length * rowH + axisH;
  const max = Math.max(0.05, ...rows.map((r) => Math.max(r.value, r.norm ?? 0)));
  const niceMax = niceCeil(max);
  const ticks = [0, niceMax / 2, niceMax];
  const x = (v: number) => labelW + (Math.min(v, niceMax) / niceMax) * plotW;

  return (
    <div ref={ref} className="chart">
      <svg width={width} height={height} role="img" aria-label={title} className="chart-svg">
        <title>{title}</title>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={top - 2} y2={top + rows.length * rowH} className="grid" />
            <text x={x(t)} y={height - 6} className="tick" textAnchor={t === 0 ? 'start' : t === niceMax ? 'end' : 'middle'}>
              {pct(t, 0)}%
            </text>
          </g>
        ))}
        {rows.map((r, i) => {
          const y = top + i * rowH;
          const barH = hasNorm ? 13 : 16;
          return (
            <g key={r.key} className={r.engine ? engineClass(r.engine) : 'e-ink'}>
              <text x={labelW - 10} y={y + (hasNorm ? 14 : 13)} className={`label${r.strong ? ' strong' : ''}`} textAnchor="end">
                {r.label}
              </text>
              <rect x={labelW} y={y + 2} width={Math.max(1.5, x(r.value) - labelW)} height={barH} className="bar" rx={2} />
              {r.norm != null && (
                <rect x={labelW} y={y + 2 + barH + 2} width={Math.max(1.5, x(r.norm) - labelW)} height={8} className="bar norm" rx={2} />
              )}
              <text x={width - 2} y={y + (hasNorm ? 14 : 13)} className={`value${r.strong ? ' strong' : ''}`} textAnchor="end">
                {pct(r.value)}
              </text>
              {r.value > niceMax && (
                <text x={x(niceMax) - 4} y={y + 13} className="clip" textAnchor="end">
                  ›
                </text>
              )}
            </g>
          );
        })}
        <line x1={labelW} x2={labelW + plotW} y1={top + rows.length * rowH} y2={top + rows.length * rowH} className="axis" />
      </svg>
      {hasNorm && (
        <ul className="legend chart-legend">
          <li>
            <svg width="22" height="10" aria-hidden>
              <rect width="22" height="10" rx="2" className="bar e-ink-fill" />
            </svg>
            CER (raw, %)
          </li>
          <li>
            <svg width="22" height="8" aria-hidden>
              <rect width="22" height="8" rx="2" className="bar norm e-ink-fill" />
            </svg>
            CER normalised (case and punctuation ignored)
          </li>
        </ul>
      )}
      {desc && <p className="chart-desc">{desc}</p>}
    </div>
  );
}

function niceCeil(v: number): number {
  const steps = [0.05, 0.1, 0.2, 0.25, 0.4, 0.5, 0.6, 0.8, 1, 1.2, 1.5, 2];
  return steps.find((s) => s >= v) ?? Math.ceil(v);
}
