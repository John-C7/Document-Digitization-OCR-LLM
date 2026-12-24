import { CircleAlert, Info } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { api } from '../../api/client';
import type { Run, Score } from '../../api/types';
import { CerBars, type BarRow } from '../../components/charts/CerBars';
import { ReliabilityChart } from '../../components/charts/ReliabilityChart';
import {
  buildNamedExperiments,
  confidenceHistogram,
  correctionAndReviewStats,
  engineDisagreementMatrix,
  formatBytesKb,
  latencyBreakdown,
  perPageAnalysis,
  type ConfidenceBin,
} from '../../lib/analytics';
import { ENGINES, engineClass } from '../../lib/engines';
import {
  bestSingle,
  datasetLabel,
  datasetNames,
  results as bundledResults,
  systemLabel,
  type DatasetResults,
  type EvalResults,
} from '../../lib/eval';
import { ms, pct, stageName } from '../../lib/format';
import { useWidth } from '../../lib/useWidth';
import '../../styles/analytics.css';

interface Props {
  run: Run;
  labels: (e: string) => string;
}

const FLAG_THRESHOLD = 0.6;

function niceMaxWer(v: number): number {
  const steps = [0.1, 0.2, 0.25, 0.4, 0.5, 0.6, 0.8, 1, 1.2, 1.5, 2];
  return steps.find((s) => s >= v) ?? Math.ceil(v);
}

/** Accessible horizontal bar chart for WER (lower is better), matching CerBars styling. */
function WerBars({ rows, title }: { rows: BarRow[]; title: string }) {
  const [ref, width] = useWidth<HTMLDivElement>(460);
  const labelW = Math.min(156, Math.max(92, width * 0.32));
  const valueW = 54;
  const plotW = Math.max(60, width - labelW - valueW);
  const rowH = 26;
  const top = 6;
  const axisH = 24;
  const height = top + rows.length * rowH + axisH;
  const max = Math.max(0.1, ...rows.map((r) => r.value));
  const ceil = niceMaxWer(max);
  const ticks = [0, ceil / 2, ceil];
  const x = (v: number) => labelW + (Math.min(v, ceil) / ceil) * plotW;

  return (
    <div ref={ref} className="chart">
      <svg width={width} height={height} role="img" aria-label={title} className="chart-svg">
        <title>{title}</title>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={top - 2} y2={top + rows.length * rowH} className="grid" />
            <text x={x(t)} y={height - 6} className="tick" textAnchor={t === 0 ? 'start' : t === ceil ? 'end' : 'middle'}>
              {pct(t, 0)}%
            </text>
          </g>
        ))}
        {rows.map((r, i) => {
          const y = top + i * rowH;
          return (
            <g key={r.key} className={r.engine ? engineClass(r.engine) : 'e-ink'}>
              <title>{`${r.label}: ${pct(r.value)}% WER`}</title>
              <text x={labelW - 10} y={y + 13} className={`label${r.strong ? ' strong' : ''}`} textAnchor="end">
                {r.label}
              </text>
              <rect x={labelW} y={y + 2} width={Math.max(1.5, x(r.value) - labelW)} height={16} className="bar" rx={2} />
              <text x={width - 2} y={y + 13} className={`value${r.strong ? ' strong' : ''}`} textAnchor="end">
                {pct(r.value)}
              </text>
            </g>
          );
        })}
        <line x1={labelW} x2={labelW + plotW} y1={top + rows.length * rowH} y2={top + rows.length * rowH} className="axis" />
      </svg>
    </div>
  );
}

/** 10-bin confidence distribution histogram shading the < 0.6 flagged region. */
function ConfidenceHistogramChart({ bins }: { bins: ConfidenceBin[] }) {
  const [ref, width] = useWidth<HTMLDivElement>(460);
  const w = Math.max(260, width);
  const m = { l: 38, r: 12, t: 36, b: 36 };
  const plotW = w - m.l - m.r;
  const plotH = 150;
  const H = plotH + m.t + m.b;
  const maxCount = Math.max(1, ...bins.map((b) => b.count));
  const x = (v: number) => m.l + v * plotW;
  const y = (count: number) => m.t + plotH - (count / maxCount) * plotH;
  const yTicks = [0, Math.round(maxCount / 2), maxCount].filter((v, i, arr) => arr.indexOf(v) === i);

  return (
    <div ref={ref} className="chart">
      <svg width={w} height={H} role="img" aria-label="Word confidence distribution histogram" className="chart-svg">
        <title>Word confidence distribution (flagged below {FLAG_THRESHOLD})</title>
        <rect x={x(0)} y={m.t} width={x(FLAG_THRESHOLD) - x(0)} height={plotH} className="flag-band" />
        <text x={x(0) + 4} y={12} className="tick">
          <tspan className="flag-key">■</tspan> flagged band (&lt; {FLAG_THRESHOLD.toFixed(1)})
        </text>
        {yTicks.map((t) => (
          <g key={t}>
            <line x1={m.l} x2={m.l + plotW} y1={y(t)} y2={y(t)} className="grid" />
            <text x={m.l - 6} y={y(t) + 4} className="tick" textAnchor="end">
              {t}
            </text>
          </g>
        ))}
        {bins.map((b) => {
          const bx = x(b.lo) + 2;
          const bw = Math.max(2, x(b.hi) - x(b.lo) - 4);
          const barH = b.count > 0 ? Math.max(2, m.t + plotH - y(b.count)) : 0;
          const isFlagBand = b.hi <= FLAG_THRESHOLD + 1e-6;
          return (
            <g key={b.lo}>
              <title>{`${b.lo.toFixed(1)}–${b.hi.toFixed(1)}: ${b.count} words (${b.flaggedCount} flagged)`}</title>
              {b.count > 0 && (
                <>
                  <rect
                    x={bx}
                    y={m.t + plotH - barH}
                    width={bw}
                    height={barH}
                    rx={2}
                    className={`hist-bar${isFlagBand || b.flaggedCount > 0 ? ' flagged' : ''}`}
                  />
                  <text x={bx + bw / 2} y={m.t + plotH - barH - 4} className="tick small" textAnchor="middle">
                    {b.count}
                  </text>
                </>
              )}
            </g>
          );
        })}
        {[0, 0.2, 0.4, 0.6, 0.8, 1].map((t) => (
          <text key={t} x={x(t)} y={m.t + plotH + 15} className="tick" textAnchor={t === 0 ? 'start' : t === 1 ? 'end' : 'middle'}>
            {t.toFixed(1)}
          </text>
        ))}
        <line x1={m.l} x2={m.l + plotW} y1={m.t + plotH} y2={m.t + plotH} className="axis" />
        <line x1={m.l} x2={m.l} y1={m.t} y2={m.t + plotH} className="axis" />
        <text x={m.l + plotW / 2} y={H - 4} className="axis-label" textAnchor="middle">
          ROVER word confidence
        </text>
      </svg>
    </div>
  );
}

function resolveSystemLabel(evalData: EvalResults, key: string): string {
  const fromData = evalData.engines?.find((e) => e.name === key)?.label;
  if (fromData) return fromData;
  return systemLabel(key);
}

function datasetEngineRows(evalData: EvalResults, d: DatasetResults): BarRow[] {
  const known = ENGINES.filter((e) => e in d.systems);
  const extra = Object.keys(d.systems).filter((k) => !known.includes(k as never) && !k.startsWith('rover'));
  const rovers = ['rover_equal', 'rover_no_lexicon', 'rover'].filter((k) => k in d.systems);
  return [...known, ...extra, ...rovers].map((k) => ({
    key: k,
    label:
      k === 'rover'
        ? 'ROVER'
        : k === 'rover_equal'
          ? 'ROVER (equal w.)'
          : k === 'rover_no_lexicon'
            ? 'ROVER (no lex.)'
            : resolveSystemLabel(evalData, k),
    value: d.systems[k].cer,
    norm: d.systems[k].cer_norm,
    engine: k.startsWith('rover') ? undefined : k,
    strong: k === 'rover',
  }));
}

export function AnalyticsTab({ run, labels }: Props) {
  const [evalData, setEvalData] = useState<EvalResults>(bundledResults);
  const [evalSource, setEvalSource] = useState<'live' | 'bundled'>('bundled');
  const [evalLoading, setEvalLoading] = useState(true);
  const [datasetOverride, setDatasetOverride] = useState<string | null>(null);

  useEffect(() => {
    const ac = new AbortController();
    api
      .evalResults(ac.signal)
      .then((live) => {
        if (ac.signal.aborted) return;
        setEvalData(live);
        setEvalSource('live');
      })
      .catch(() => {
        if (ac.signal.aborted) return;
        setEvalData(bundledResults);
        setEvalSource('bundled');
      })
      .finally(() => {
        if (!ac.signal.aborted) setEvalLoading(false);
      });
    return () => ac.abort();
  }, []);

  const names = useMemo(() => datasetNames(evalData), [evalData]);
  const activeDataset = datasetOverride && names.includes(datasetOverride) ? datasetOverride : (names[0] ?? '');
  const d = activeDataset ? evalData.datasets[activeDataset] : undefined;

  const histogram = useMemo(() => confidenceHistogram(run, 10), [run]);
  const matrix = useMemo(() => engineDisagreementMatrix(run), [run]);
  const latency = useMemo(() => latencyBreakdown(run), [run]);
  const workflow = useMemo(() => correctionAndReviewStats(run), [run]);
  const pages = useMemo(() => perPageAnalysis(run), [run]);
  const experiments = useMemo(() => buildNamedExperiments(evalData, activeDataset), [evalData, activeDataset]);

  const metricRows: BarRow[] = useMemo(() => {
    const m = run.metrics;
    if (!m) return [];
    const list: { key: string; label: string; s: Score; engine?: string; strong?: boolean }[] = [
      ...run.engines_used.filter((e) => m.engines[e]).map((e) => ({ key: e, label: labels(e), s: m.engines[e], engine: e })),
      { key: 'rover', label: 'ROVER consensus', s: m.consensus, strong: true },
      ...(m.corrected ? [{ key: 'corrected', label: 'Corrected', s: m.corrected, strong: true }] : []),
      ...(m.reviewed ? [{ key: 'reviewed', label: 'Reviewed (final)', s: m.reviewed, strong: true }] : []),
    ];
    return list.map((r) => ({ key: r.key, label: r.label, value: r.s.cer, norm: r.s.cer_norm, engine: r.engine, strong: r.strong }));
  }, [run, labels]);

  const werRows: BarRow[] = useMemo(() => {
    const m = run.metrics;
    if (!m) return [];
    const list: { key: string; label: string; s: Score; engine?: string; strong?: boolean }[] = [
      ...run.engines_used.filter((e) => m.engines[e]).map((e) => ({ key: e, label: labels(e), s: m.engines[e], engine: e })),
      { key: 'rover', label: 'ROVER consensus', s: m.consensus, strong: true },
      ...(m.corrected ? [{ key: 'corrected', label: 'Corrected', s: m.corrected, strong: true }] : []),
      ...(m.reviewed ? [{ key: 'reviewed', label: 'Reviewed (final)', s: m.reviewed, strong: true }] : []),
    ];
    return list.map((r) => ({ key: r.key, label: r.label, value: r.s.wer, engine: r.engine, strong: r.strong }));
  }, [run, labels]);

  const hasMultiEngineVotes = useMemo(() => {
    if (matrix.engines.length < 2) return false;
    for (let i = 0; i < matrix.engines.length; i++) {
      for (let j = i + 1; j < matrix.engines.length; j++) {
        if (matrix.cells[i][j].compared > 0) return true;
      }
    }
    return false;
  }, [matrix]);

  return (
    <div className="tab-body analytics-tab">
      {/* Section 1: Active Run Accuracy */}
      <section className="analytics-section" aria-labelledby="an-acc-heading">
        <h3 id="an-acc-heading" className="analytics-title">
          Active Run Accuracy (CER &amp; WER)
        </h3>
        {run.metrics ? (
          <>
            <div className="analytics-chart-card">
              <p className="analytics-sub">Character Error Rate (lower is better)</p>
              <CerBars title="Active run CER per system" rows={metricRows} />
            </div>
            <div className="analytics-chart-card">
              <p className="analytics-sub">Word Error Rate (%, lower is better)</p>
              <WerBars title="Active run WER per system" rows={werRows} />
            </div>
          </>
        ) : (
          <div className="notice" role="status">
            <Info aria-hidden />
            <p>No ground truth for this run — CER and WER are unavailable.</p>
          </div>
        )}
      </section>

      {/* Section 2: Confidence Distribution Histogram */}
      <section className="analytics-section" aria-labelledby="an-conf-heading">
        <h3 id="an-conf-heading" className="analytics-title">
          Confidence Distribution
        </h3>
        <div className="analytics-chart-card">
          {workflow.totalWords > 0 ? (
            <ConfidenceHistogramChart bins={histogram} />
          ) : (
            <p className="hint">No words recorded in this run.</p>
          )}
        </div>
      </section>

      {/* Section 3: Engine Disagreement Heatmap */}
      <section className="analytics-section" aria-labelledby="an-dis-heading">
        <h3 id="an-dis-heading" className="analytics-title">
          Engine Disagreement Matrix
        </h3>
        {hasMultiEngineVotes ? (
          <div className="heatmap-wrap">
            <table className="heatmap-table" aria-label="Pairwise engine disagreement rates">
              <thead>
                <tr>
                  <th scope="col">Engine</th>
                  {matrix.engines.map((e) => (
                    <th key={e} scope="col">
                      {labels(e)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {matrix.engines.map((rowEngine, i) => (
                  <tr key={rowEngine}>
                    <th scope="row">
                      <span className={`eng-dot ${engineClass(rowEngine)}`} aria-hidden />
                      {labels(rowEngine)}
                    </th>
                    {matrix.cells[i].map((cell) => {
                      const isDiag = cell.a === cell.b;
                      const style =
                        !isDiag && cell.rate != null
                          ? {
                              background: `color-mix(in srgb, var(--conf-low) ${Math.round(Math.min(1, cell.rate) * 48)}%, var(--paper))`,
                            }
                          : undefined;
                      return (
                        <td
                          key={cell.b}
                          className={`heatmap-cell${isDiag ? ' diag' : cell.rate == null ? ' empty' : ''}`}
                          style={style}
                          title={`${labels(cell.a)} vs ${labels(cell.b)}: ${cell.disagree}/${cell.compared} disagreed`}
                        >
                          <span className="heatmap-rate">{cell.rate == null ? '—' : `${pct(cell.rate, 0)}%`}</span>
                          <span className="heatmap-n">
                            {cell.disagree}/{cell.compared}
                          </span>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="analytics-muted-box">
            Fewer than two engines recorded overlapping votes for this run — pairwise disagreement is unavailable.
          </div>
        )}
      </section>

      {/* Section 4: Processing Latency & Peak Memory */}
      <section className="analytics-section" aria-labelledby="an-lat-heading">
        <div className="analytics-section-head">
          <h3 id="an-lat-heading" className="analytics-title">
            Processing Latency &amp; Peak Memory
          </h3>
          <span className="hint num">Total {ms(latency.totalMs)}</span>
        </div>

        {latency.stages.length > 0 ? (
          <ul className="latency-list" aria-label="Stage timing breakdown">
            {latency.stages.map((st) => (
              <li key={st.stage} className="latency-row">
                <div className="latency-meta">
                  <span className="latency-stage">{stageName(st.stage, labels)}</span>
                  <span className="latency-val">
                    {ms(st.totalMs)} ({pct(st.share, 0)}%)
                  </span>
                </div>
                <div className="latency-track" aria-hidden>
                  <div className="latency-fill" style={{ width: `${Math.min(100, st.share * 100)}%` }} />
                </div>
              </li>
            ))}
          </ul>
        ) : (
          <div className="analytics-muted-box">No per-stage timings recorded for this run.</div>
        )}

        {latency.hasProfile ? (
          <div className="kpi-grid">
            <div className="kpi-card">
              <span className="kpi-label">Peak memory</span>
              <span className="kpi-value">{formatBytesKb(latency.peakMemKb)}</span>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Cold start</span>
              <span className="kpi-value">
                {latency.perPage.some((p) => p.coldStart === true)
                  ? 'Yes'
                  : latency.perPage.every((p) => p.coldStart === null)
                    ? '—'
                    : 'No'}
              </span>
            </div>
          </div>
        ) : (
          <div className="notice" role="status">
            <CircleAlert aria-hidden />
            <p>Memory not profiled — enable profiling in run options.</p>
          </div>
        )}
      </section>

      {/* Section 5: Correction & Review Workload */}
      <section className="analytics-section" aria-labelledby="an-wf-heading">
        <h3 id="an-wf-heading" className="analytics-title">
          Correction &amp; Review Workload
        </h3>
        <div className="kpi-grid">
          <div className={`kpi-card${workflow.flaggedWords > 0 ? ' warn' : ' good'}`}>
            <span className="kpi-label">Flagged words</span>
            <span className="kpi-value">{workflow.flaggedWords}</span>
            <span className="kpi-note">{pct(workflow.flaggedRate)}% of {workflow.totalWords}</span>
          </div>
          <div className="kpi-card">
            <span className="kpi-label">LLM changed</span>
            <span className="kpi-value">{workflow.hasCorrection ? workflow.changedWords : '—'}</span>
            <span className="kpi-note">{workflow.hasCorrection ? `${workflow.revertedWords} reverted` : 'Not run'}</span>
          </div>
          <div className="kpi-card">
            <span className="kpi-label">Reviewed</span>
            <span className="kpi-value">{workflow.hasReview ? workflow.decidedWords : '—'}</span>
            <span className="kpi-note">
              {workflow.hasReview ? `${workflow.reviewChanged} edited · ${workflow.flaggedDecided} flagged` : 'No review'}
            </span>
          </div>
          <div className={`kpi-card${workflow.remainingFlagged > 0 ? ' warn' : ' good'}`}>
            <span className="kpi-label">Remaining flagged</span>
            <span className="kpi-value">{workflow.remainingFlagged}</span>
            <span className="kpi-note">{workflow.reviewWorkloadPct.toFixed(1)}% of words</span>
          </div>
        </div>

        {workflow.rejectedReasons.length > 0 && (
          <div className="table-wrap">
            <table className="booktabs">
              <caption>LLM suggestion rejection reasons</caption>
              <thead>
                <tr>
                  <th scope="col">Reason</th>
                  <th scope="col" className="n">
                    Count
                  </th>
                </tr>
              </thead>
              <tbody>
                {workflow.rejectedReasons.map(([reason, count]) => (
                  <tr key={reason}>
                    <th scope="row">{reason}</th>
                    <td className="n">{count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Section 6: Per-Page Breakdown Table */}
      <section className="analytics-section" aria-labelledby="an-pages-heading">
        <h3 id="an-pages-heading" className="analytics-title">
          Per-Page Breakdown
        </h3>
        <div className="table-wrap">
          <table className="booktabs">
            <thead>
              <tr>
                <th scope="col">Page</th>
                <th scope="col">Detector</th>
                <th scope="col" className="n">
                  Lines
                </th>
                <th scope="col" className="n">
                  Words
                </th>
                <th scope="col" className="n">
                  Flagged
                </th>
                <th scope="col" className="n">
                  Conf.
                </th>
                <th scope="col" className="n">
                  Latency
                </th>
                <th scope="col" className="n">
                  Mem.
                </th>
                <th scope="col" className="n">
                  T / R
                </th>
              </tr>
            </thead>
            <tbody>
              {pages.map((p) => (
                <tr key={p.index}>
                  <th scope="row" className="num">
                    {p.index + 1}
                  </th>
                  <td>{p.detector}</td>
                  <td className="n">{p.lines}</td>
                  <td className="n">{p.words}</td>
                  <td className="n">{p.words > 0 ? `${pct(p.flaggedRate, 0)}%` : '—'}</td>
                  <td className="n">{p.meanConf == null ? '—' : `${pct(p.meanConf, 0)}%`}</td>
                  <td className="n">{ms(p.totalMs)}</td>
                  <td className="n">{formatBytesKb(p.peakMemKb)}</td>
                  <td className="n">
                    {p.tableCount}/{p.regionCount}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="hint">T / R = detected tables / layout regions.</p>
      </section>

      {/* Section 7: Benchmark & Research Comparison */}
      <section className="analytics-section" aria-labelledby="an-bench-heading">
        <div className="analytics-section-head">
          <h3 id="an-bench-heading" className="analytics-title">
            Benchmark &amp; Research Comparison
          </h3>
          <span className={`prov-badge ${evalSource}`}>
            {evalSource === 'live' ? 'Live /api/eval' : evalLoading ? 'Loading… (snapshot)' : 'Bundled snapshot'}
          </span>
        </div>

        <div className="prov-bar">
          <span>Generated {evalData.generated}</span>
          <span>· {evalData.machine}</span>
          <span>· commit {evalData.commit ? <code>{evalData.commit}</code> : 'unrecorded'}</span>
        </div>

        {names.length > 0 && (
          <div className="analytics-dataset-bar">
            <span className="field-label">Dataset</span>
            <div className="seg" role="group" aria-label="Benchmark dataset">
              {names.map((n) => (
                <button key={n} type="button" aria-pressed={n === activeDataset} onClick={() => setDatasetOverride(n)}>
                  {datasetLabel(n, evalData.datasets[n])}
                </button>
              ))}
            </div>
          </div>
        )}

        {d && (
          <>
            <div className="analytics-chart-card">
              <p className="analytics-sub">Accuracy by OCR Engine ({datasetLabel(activeDataset, d)})</p>
              <CerBars
                title={`Benchmark CER by engine on ${datasetLabel(activeDataset, d)}`}
                rows={datasetEngineRows(evalData, d)}
              />
            </div>

            <div className="table-wrap">
              <table className="booktabs">
                <caption>Accuracy by Dataset</caption>
                <thead>
                  <tr>
                    <th scope="col">Dataset</th>
                    <th scope="col" className="n">
                      n
                    </th>
                    <th scope="col">Best single</th>
                    <th scope="col" className="n">
                      Single CER
                    </th>
                    <th scope="col" className="n">
                      ROVER CER
                    </th>
                    <th scope="col" className="n">
                      ROVER WER
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {names.map((name) => {
                    const ds = evalData.datasets[name];
                    const best = bestSingle(ds);
                    const rover = ds.systems.rover;
                    return (
                      <tr key={name}>
                        <th scope="row">{datasetLabel(name, ds)}</th>
                        <td className="n">{ds.items}</td>
                        <td>{best ? resolveSystemLabel(evalData, best.name) : '—'}</td>
                        <td className="n">{best ? `${pct(best.score.cer)}%` : '—'}</td>
                        <td className="n">{rover ? `${pct(rover.cer)}%` : '—'}</td>
                        <td className="n">{rover ? `${pct(rover.wer)}%` : '—'}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {d.calibration && (
              <div className="analytics-chart-card">
                <p className="analytics-sub">Confidence Reliability Diagram ({datasetLabel(activeDataset, d)})</p>
                <ReliabilityChart
                  calibration={d.calibration}
                  title={`Reliability diagram on ${datasetLabel(activeDataset, d)}`}
                />
                <dl className="analytics-facts">
                  <div>
                    <dt>ECE</dt>
                    <dd>{d.calibration.ece.toFixed(3)}</dd>
                  </div>
                  <div>
                    <dt>Words scored</dt>
                    <dd>{d.calibration.words}</dd>
                  </div>
                  <div>
                    <dt>Flagged error rate</dt>
                    <dd>{pct(d.calibration.flagged_error_rate)}%</dd>
                  </div>
                  <div>
                    <dt>Unflagged error rate</dt>
                    <dd>{pct(d.calibration.unflagged_error_rate)}%</dd>
                  </div>
                  <div>
                    <dt>Errors caught by flags</dt>
                    <dd>{pct(d.calibration.errors_caught_by_flags)}%</dd>
                  </div>
                </dl>
              </div>
            )}
          </>
        )}

        <div className="table-wrap">
          <table className="booktabs">
            <caption>Named Experiment Comparison{activeDataset && d ? ` (${datasetLabel(activeDataset, d)})` : ''}</caption>
            <thead>
              <tr>
                <th scope="col">Experiment</th>
                <th scope="col">Status</th>
                <th scope="col" className="n">
                  CER
                </th>
                <th scope="col" className="n">
                  WER
                </th>
                <th scope="col" className="n">
                  CER norm.
                </th>
                <th scope="col" className="n">
                  WER norm.
                </th>
                <th scope="col" className="n">
                  n
                </th>
              </tr>
            </thead>
            <tbody>
              {experiments.map((exp) => (
                <tr key={exp.id} className={exp.measured ? undefined : 'exp-unmeasured'}>
                  <th scope="row">
                    {exp.name}
                    {exp.note && <span className="exp-note">{exp.note}</span>}
                  </th>
                  <td>
                    <span className={`exp-badge ${exp.measured ? 'measured' : 'unmeasured'}`}>
                      {exp.measured ? 'Measured' : 'Not measured'}
                    </span>
                  </td>
                  <td className="n">{exp.cer == null ? '—' : `${pct(exp.cer)}%`}</td>
                  <td className="n">{exp.wer == null ? '—' : `${pct(exp.wer)}%`}</td>
                  <td className="n">{exp.cerNorm == null ? '—' : `${pct(exp.cerNorm)}%`}</td>
                  <td className="n">{exp.werNorm == null ? '—' : `${pct(exp.werNorm)}%`}</td>
                  <td className="n">{exp.items ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
