import { CircleAlert, LoaderCircle } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { api, ApiError } from '../../api/client';
import type { Run, Score } from '../../api/types';
import { CerBars } from '../../components/charts/CerBars';
import { engineClass } from '../../lib/engines';
import { pct } from '../../lib/format';

interface Props {
  run: Run;
  onRun: (run: Run) => void;
  labels: (e: string) => string;
}

const COLS: { key: keyof Score; label: string }[] = [
  { key: 'cer', label: 'CER' },
  { key: 'wer', label: 'WER' },
  { key: 'cer_norm', label: 'CER norm.' },
  { key: 'wer_norm', label: 'WER norm.' },
];

function ScoreForm({ run, onRun, initial, label }: Props & { initial: string; label: string }) {
  const [text, setText] = useState(initial);
  const [busyFor, setBusyFor] = useState<string | null>(null);
  const [errorState, setErrorState] = useState<{ runId: string; message: string } | null>(null);
  const runIdRef = useRef(run.id);
  useEffect(() => {
    runIdRef.current = run.id;
  }, [run.id]);
  const busy = busyFor === run.id;
  const error = errorState?.runId === run.id ? errorState.message : null;
  const submit = async () => {
    const targetId = run.id;
    setBusyFor(targetId);
    setErrorState((prev) => (prev?.runId === targetId ? null : prev));
    try {
      const updated = await api.score(targetId, text);
      if (runIdRef.current === targetId) onRun(updated);
    } catch (ex) {
      if (runIdRef.current === targetId) {
        setErrorState({
          runId: targetId,
          message: ex instanceof ApiError ? ex.message : ex instanceof Error ? ex.message : String(ex),
        });
      }
    } finally {
      setBusyFor((prev) => (prev === targetId ? null : prev));
    }
  };
  return (
    <form
      className="score-form"
      onSubmit={(e) => {
        e.preventDefault();
        void submit();
      }}
    >
      <label className="field-label" htmlFor="score-gt">
        {label}
      </label>
      <textarea
        id="score-gt"
        rows={6}
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder="Type or paste what the page actually says."
        spellCheck={false}
      />
      <button type="submit" className="btn btn-primary" disabled={busy || !text.trim()}>
        {busy && <LoaderCircle className="spin" aria-hidden />} Score
      </button>
      {error && (
        <div className="notice error" role="alert">
          <CircleAlert aria-hidden />
          <p>{error}</p>
        </div>
      )}
    </form>
  );
}

export function MetricsTab(props: Props) {
  const { run, labels } = props;
  const m = run.metrics;
  if (!m) {
    return (
      <div className="tab-body metrics-tab">
        <p className="tab-intro">
          No ground truth for this run. Paste the true text to score every engine, the ROVER consensus and any correction.
        </p>
        <ScoreForm {...props} initial="" label="Ground truth" />
      </div>
    );
  }

  const rows: { key: string; label: string; s: Score; engine?: string; strong?: boolean }[] = [
    ...run.engines_used.filter((e) => m.engines[e]).map((e) => ({ key: e, label: labels(e), s: m.engines[e], engine: e })),
    { key: 'rover', label: 'ROVER consensus', s: m.consensus, strong: true },
    ...(m.corrected ? [{ key: 'corrected', label: 'Corrected', s: m.corrected, strong: true }] : []),
    ...(m.reviewed ? [{ key: 'reviewed', label: 'Reviewed (final)', s: m.reviewed, strong: true }] : []),
  ];
  const best = Object.fromEntries(COLS.map((c) => [c.key, Math.min(...rows.map((r) => r.s[c.key]))]));

  return (
    <div className="tab-body metrics-tab">
      <div className="table-wrap">
        <table className="booktabs">
          <caption>
            Error rates (%) against the ground truth ({m.consensus.ref_chars} characters, {m.consensus.ref_words} words). Lower is
            better; best per column in bold. <em>Norm.</em> ignores case and punctuation.
          </caption>
          <thead>
            <tr>
              <th scope="col">System</th>
              {COLS.map((c) => (
                <th key={c.key} scope="col" className="n">
                  {c.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.key} className={r.key === 'rover' ? 'midrule' : undefined}>
                <th scope="row">
                  {r.engine && <span className={`eng-dot ${engineClass(r.engine)}`} aria-hidden />}
                  {r.strong ? <strong>{r.label}</strong> : r.label}
                </th>
                {COLS.map((c) => (
                  <td key={c.key} className={`n${r.s[c.key] === best[c.key] ? ' best' : ''}`}>
                    {pct(r.s[c.key])}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <figure className="figure">
        <CerBars
          title="CER per system"
          rows={rows.map((r) => ({ key: r.key, label: r.label, value: r.s.cer, norm: r.s.cer_norm, engine: r.engine, strong: r.strong }))}
        />
        <figcaption>CER per system (%), raw and normalised.</figcaption>
      </figure>

      <details className="rescore">
        <summary>Score against a different transcript</summary>
        <ScoreForm {...props} initial={run.ground_truth ?? ''} label="Ground truth" />
      </details>
    </div>
  );
}
