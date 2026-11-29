import { Check, CircleAlert, LoaderCircle, Minus, ScanLine, Square } from 'lucide-react';
import { engineLabel } from '../lib/engines';
import { ms } from '../lib/format';
import type { Progress } from './progress';

interface Props {
  running: boolean;
  progress: Progress | null;
  error: string | null;
  disabledReason: string | null;
  onRun: () => void;
  onCancel: () => void;
  labels: (engine: string) => string;
  /** "Digitize 4 files", "Resume (3 left)"… (spec 009); defaults to "Digitize". */
  runLabel?: string;
  /** The server was asked to stop the run and hasn't confirmed yet. */
  stopping?: boolean;
  /** Which file of a batch is being read, e.g. "File 2 of 4: page-2.jpg". */
  batchNote?: string | null;
}

function stepLabel(key: string, labels: (e: string) => string) {
  if (key === 'preprocess') return 'Preprocess';
  if (key === 'detect') return 'Detect lines';
  if (key === 'rover') return 'ROVER vote';
  if (key.startsWith('read:')) return `Read: ${labels(key.slice(5)) || engineLabel(key.slice(5))}`;
  return key;
}

export function RunControl({ running, progress, error, disabledReason, onRun, onCancel, labels, runLabel, stopping, batchNote }: Props) {
  const showList = progress && (running || error || progress.steps.some((s) => s.status !== 'pending'));
  return (
    <section className="panel-section run-control" aria-labelledby="h-run">
      <h2 id="h-run" className="visually-hidden">
        Run
      </h2>
      {!running && (
        <>
          <button
            type="button"
            className="btn btn-primary btn-block btn-run"
            onClick={onRun}
            disabled={!!disabledReason}
            aria-describedby={disabledReason ? 'run-reason' : undefined}
          >
            <ScanLine aria-hidden /> {runLabel ?? (error ? 'Try again' : 'Digitize')}
          </button>
          {disabledReason && (
            <p id="run-reason" className="hint run-reason">
              {disabledReason}
            </p>
          )}
        </>
      )}

      {showList && !running && !error && (
        <details className="last-run">
          <summary>
            Last run: {progress.steps.filter((s) => s.status === 'done').length} of {progress.steps.length} stages
            {progress.lines != null ? `, ${progress.lines} ${progress.lines === 1 ? 'line' : 'lines'}` : ''}
          </summary>
          <StepList progress={progress} labels={labels} />
        </details>
      )}

      {showList && (running || error) && (
        <div className="progress" aria-live="polite">
          {batchNote && <p className="batch-note">{batchNote}</p>}
          {progress.pages > 1 && (
            <p className="hint">
              Page {Math.min(progress.page + 1, progress.pages)} of {progress.pages}
            </p>
          )}
          <StepList progress={progress} labels={labels} />
          {running && (
            <button type="button" className="btn btn-quiet btn-small" onClick={onCancel} disabled={stopping}>
              {stopping ? <LoaderCircle className="spin" aria-hidden /> : <Square aria-hidden />}
              {stopping ? 'Stopping at the next step…' : 'Stop'}
            </button>
          )}
        </div>
      )}

      {error && (
        <div className="notice error" role="alert">
          <CircleAlert aria-hidden />
          <div>
            <p>{error}</p>
          </div>
        </div>
      )}
    </section>
  );
}

function StepList({ progress, labels }: { progress: Progress; labels: (e: string) => string }) {
  return (
    <ol className="steps">
      {progress.steps.map((s) => (
        <li key={s.key} className={`step st-${s.status}`}>
          <span className="step-icon" aria-hidden>
            {s.status === 'running' && <LoaderCircle className="spin" />}
            {s.status === 'done' && <Check />}
            {s.status === 'skip' && <Minus />}
            {s.status === 'pending' && <span className="step-pending" />}
          </span>
          <span className="step-name">
            {stepLabel(s.key, labels)}
            {s.key === 'detect' && progress.lines != null && (
              <span className="step-extra">
                {' '}
                · {progress.lines} {progress.lines === 1 ? 'line' : 'lines'}
              </span>
            )}
            {s.status === 'skip' && <span className="step-reason">skipped{s.reason ? `: ${s.reason}` : ''}</span>}
          </span>
          <span className="step-ms num">{s.status === 'done' ? ms(s.ms) : s.status === 'running' ? '…' : ''}</span>
          <span className="visually-hidden">{s.status === 'pending' ? 'waiting' : s.status}</span>
        </li>
      ))}
    </ol>
  );
}
