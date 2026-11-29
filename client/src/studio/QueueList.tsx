import { Ban, Check, CircleAlert, Clock, LoaderCircle, X } from 'lucide-react';
import { Link } from 'react-router';
import { bytes } from '../lib/format';
import { summary, type QueueItem } from '../lib/queue';

interface Props {
  items: QueueItem[];
  running: boolean;
  onRemove: (id: string) => void;
  onClearFinished: () => void;
}

const STATE = {
  waiting: { icon: Clock, label: 'waiting' },
  running: { icon: LoaderCircle, label: 'reading' },
  done: { icon: Check, label: 'done' },
  failed: { icon: CircleAlert, label: 'failed' },
  cancelled: { icon: Ban, label: 'stopped' },
} as const;

/** The batch queue (spec 009): one row per file, in the order they will be read. */
export function QueueList({ items, running, onRemove, onClearFinished }: Props) {
  const s = summary(items);
  return (
    <div className="queue" aria-labelledby="queue-title">
      <div className="queue-head">
        <h3 id="queue-title" className="field-label">
          Queue · {s.done} of {s.total} done{s.failed ? ` · ${s.failed} failed` : ''}
        </h3>
        {s.done + s.failed + s.cancelled > 0 && !running && (
          <button type="button" className="btn btn-small btn-quiet" onClick={onClearFinished}>
            Clear finished
          </button>
        )}
      </div>
      <ol className="queue-list">
        {items.map((it) => {
          const { icon: Icon, label } = STATE[it.state];
          return (
            <li key={it.id} className={`queue-item q-${it.state}`}>
              <Icon aria-hidden className={it.state === 'running' ? 'spin' : undefined} />
              <span className="queue-name" title={it.error ?? it.file.name}>
                {it.state === 'done' && it.runId ? <Link to={`/studio/runs/${it.runId}`}>{it.file.name}</Link> : it.file.name}
                {it.error && <span className="queue-error">{it.error}</span>}
              </span>
              <span className="hint num">{it.state === 'waiting' ? bytes(it.file.size) : label}</span>
              {it.state === 'waiting' ? (
                <button type="button" className="icon-btn" onClick={() => onRemove(it.id)} aria-label={`Remove ${it.file.name} from the queue`}>
                  <X aria-hidden />
                </button>
              ) : (
                <span className="visually-hidden">{label}</span>
              )}
            </li>
          );
        })}
      </ol>
    </div>
  );
}
