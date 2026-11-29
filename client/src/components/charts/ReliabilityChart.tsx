import type { Calibration } from '../../lib/eval';
import { pct } from '../../lib/format';
import { useWidth } from '../../lib/useWidth';

interface Props {
  calibration: Calibration;
  flagBelow?: number;
  title: string;
}

/** Reliability diagram: accuracy per confidence bin against the diagonal (perfect calibration). */
export function ReliabilityChart({ calibration, flagBelow = 0.6, title }: Props) {
  const [ref, width] = useWidth<HTMLDivElement>(420);
  const size = Math.min(width, 440);
  const m = { l: 44, r: 12, t: 34, b: 44 };
  const w = size - m.l - m.r;
  const h = Math.round(w * 0.78);
  const H = h + m.t + m.b;
  const x = (v: number) => m.l + v * w;
  const y = (v: number) => m.t + (1 - v) * h;
  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1];
  const maxN = Math.max(1, ...calibration.bins.map((b) => b.n));

  return (
    <div ref={ref} className="chart">
      <svg width={size} height={H} role="img" aria-label={title} className="chart-svg">
        <title>{title}</title>
        {/* flagged region */}
        <rect x={x(0)} y={y(1)} width={x(flagBelow) - x(0)} height={h} className="flag-band" />
        <text x={x(0)} y={12} className="tick">
          <tspan className="flag-key">■</tspan> flagged (conf. &lt; {flagBelow})
        </text>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(0)} x2={x(1)} y1={y(t)} y2={y(t)} className="grid" />
            <text x={m.l - 8} y={y(t) + 4} className="tick" textAnchor="end">
              {t.toFixed(1)}
            </text>
            <text x={x(t)} y={m.t + h + 16} className="tick" textAnchor="middle">
              {t.toFixed(1)}
            </text>
          </g>
        ))}
        {calibration.bins.map((b) => {
          if (b.accuracy == null || b.n === 0) return null;
          const bx = x(b.lo) + 2;
          const bw = x(b.hi) - x(b.lo) - 4;
          return (
            <g key={b.lo}>
              <rect x={bx} y={y(b.accuracy)} width={bw} height={y(0) - y(b.accuracy)} className="bar rel" style={{ opacity: 0.35 + 0.65 * (b.n / maxN) }}>
                <title>{`Confidence ${b.lo.toFixed(1)}–${b.hi.toFixed(1)}: ${b.n} words, ${pct(b.accuracy)}% correct`}</title>
              </rect>
              <text x={bx + bw / 2} y={y(b.accuracy) - 5} className="tick small" textAnchor="middle">
                {b.n}
              </text>
            </g>
          );
        })}
        <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} className="diag" />
        <line x1={x(0)} x2={x(1)} y1={y(0)} y2={y(0)} className="axis" />
        <line x1={x(0)} x2={x(0)} y1={y(0)} y2={y(1)} className="axis" />
        <text x={m.l + w / 2} y={H - 6} className="axis-label" textAnchor="middle">
          Word confidence (winning vote share)
        </text>
        <text transform={`translate(12 ${m.t + h / 2}) rotate(-90)`} className="axis-label" textAnchor="middle">
          Accuracy
        </text>
        <text x={x(1)} y={12} className="label strong" textAnchor="end">
          ECE {calibration.ece.toFixed(3)}
        </text>
      </svg>
    </div>
  );
}
