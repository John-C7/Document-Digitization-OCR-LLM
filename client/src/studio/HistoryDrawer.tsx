import { CircleAlert, LoaderCircle, Search, Square, Trash2, X } from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';
import { api } from '../api/client';
import type { ActiveRun, RunSummary } from '../api/types';
import { confClass, dateTime, pct } from '../lib/format';

interface Props {
  open: boolean;
  onClose: () => void;
  currentId: string | null;
  onOpenRun: (id: string) => void;
  onDeleted: (id: string) => void;
}

export function HistoryDrawer({ open, onClose, currentId, onOpenRun, onDeleted }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [runs, setRuns] = useState<RunSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [confirm, setConfirm] = useState<string | null>(null);
  const [q, setQ] = useState('');
  const [active, setActive] = useState<ActiveRun[]>([]);
  const query = useRef(q);
  useEffect(() => {
    query.current = q;
  }, [q]);

  const load = useCallback((query: string, signal?: AbortSignal) => {
    setError(null);
    api
      .runs(query, signal)
      .then(setRuns)
      .catch((ex: Error) => {
        if (ex.name !== 'AbortError') setError(ex.message);
      });
  }, []);

  useEffect(() => {
    const d = dialog.current;
    if (!d) return;
    if (open && !d.open) d.showModal();
    if (!open && d.open) d.close();
  }, [open]);

  // search as you type (spec 010), a little after the last key
  useEffect(() => {
    if (!open) return;
    const ac = new AbortController();
    const t = window.setTimeout(() => load(q, ac.signal), q ? 220 : 0);
    return () => {
      window.clearTimeout(t);
      ac.abort();
    };
  }, [open, q, load]);

  // runs still in progress on the server (spec 009), e.g. after a reload
  useEffect(() => {
    if (!open) return;
    let stop = false;
    let timer = 0;
    let had = false;
    const tick = () =>
      api
        .activeRuns()
        .then((a) => {
          if (stop) return;
          setActive(a);
          if (a.length) timer = window.setTimeout(tick, 1500);
          else if (had) load(query.current); // the last one finished: show it in the list
          had = a.length > 0;
        })
        .catch(() => undefined);
    void tick();
    return () => {
      stop = true;
      window.clearTimeout(timer);
    };
  }, [open, load]);

  const remove = async (id: string) => {
    try {
      await api.deleteRun(id);
      setRuns((r) => r?.filter((x) => x.id !== id) ?? null);
      setConfirm(null);
      onDeleted(id);
    } catch (ex) {
      setError(ex instanceof Error ? ex.message : String(ex));
    }
  };

  return (
    <dialog
      ref={dialog}
      className="dialog drawer"
      aria-labelledby="history-title"
      onClose={onClose}
      onClick={(e) => {
        if (e.target === dialog.current) onClose(); // click on the backdrop
      }}
    >
      <div className="drawer-inner">
        <div className="dialog-head">
          <h2 id="history-title">History</h2>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Close history">
            <X aria-hidden />
          </button>
        </div>
        <p className="hint">Recent runs on this backend. Runs are stored on disk next to the server and never leave the machine.</p>
        <div className="history-search" role="search">
          <Search aria-hidden />
          <label htmlFor="history-q" className="visually-hidden">
            Search the text of every run
          </label>
          <input
            id="history-q"
            type="search"
            value={q}
            onChange={(e) => setQ(e.target.value)}
            placeholder="Search the text of every run"
            maxLength={100}
            spellCheck={false}
          />
        </div>
        {active.length > 0 && (
          <section className="history-active" aria-label="In progress">
            <h3 className="field-label">In progress</h3>
            <ul className="history-list">
              {active.map((a) => (
                <li key={a.run_id} className="history-item active">
                  <LoaderCircle className={a.state === 'running' ? 'spin' : undefined} aria-hidden />
                  <span className="history-text">
                    <span className="history-name">{a.name}</span>
                    <span className="history-meta">
                      {a.state === 'waiting' ? 'waiting for the CPU' : `${a.stage.replace('read:', 'reading: ')}`}
                      {a.pages > 1 ? ` · page ${a.page + 1} of ${a.pages}` : ''}
                    </span>
                  </span>
                  <button
                    type="button"
                    className="btn btn-small btn-quiet"
                    onClick={() => void api.cancelRun(a.run_id).catch(() => undefined)}
                    aria-label={`Stop ${a.name}`}
                  >
                    <Square aria-hidden /> Stop
                  </button>
                </li>
              ))}
            </ul>
          </section>
        )}
        {error && (
          <div className="notice error" role="alert">
            <CircleAlert aria-hidden />
            <p>{error}</p>
          </div>
        )}
        {runs == null && !error && (
          <p className="hint">
            <LoaderCircle className="spin inline-icon" aria-hidden /> Loading…
          </p>
        )}
        {runs && runs.length === 0 && <p className="empty-note">{q.trim() ? `No run contains “${q.trim()}”.` : 'No runs yet.'}</p>}
        {runs && runs.length > 0 && (
          <ul className="history-list">
            {runs.map((r) => (
              <li key={r.id} className={`history-item${r.id === currentId ? ' current' : ''}`}>
                <button
                  type="button"
                  className="history-open"
                  onClick={() => {
                    onOpenRun(r.id);
                    onClose();
                  }}
                  aria-current={r.id === currentId ? 'true' : undefined}
                >
                  <span className="history-thumb" aria-hidden>
                    {r.thumb && <img src={r.thumb} alt="" loading="lazy" />}
                  </span>
                  <span className="history-text">
                    <span className="history-name">{r.name}</span>
                    <span className="history-meta">
                      {dateTime(r.created_at)} · {r.lines} {r.lines === 1 ? 'line' : 'lines'}
                      {r.pages > 1 ? ` · ${r.pages} pages` : ''}
                    </span>
                    <span className="history-meta">
                      <span className={`dot ${confClass(r.mean_conf)}`} aria-hidden /> mean conf. {pct(r.mean_conf, 0)}%
                      {r.corrected ? ' · corrected' : ''}
                      {r.reviewed ? ` · checked ${r.reviewed[0]}/${r.reviewed[1]}` : ''}
                    </span>
                    {r.match && (
                      <span className="history-snippet">
                        {r.match.before}
                        <mark>{r.match.hit}</mark>
                        {r.match.after}
                        {r.hits && r.hits > 1 ? <span className="hint"> ({r.hits} hits)</span> : null}
                      </span>
                    )}
                  </span>
                </button>
                {confirm === r.id ? (
                  <div className="history-confirm">
                    <button type="button" className="btn btn-small btn-danger" onClick={() => remove(r.id)}>
                      Delete
                    </button>
                    <button type="button" className="btn btn-small btn-quiet" onClick={() => setConfirm(null)}>
                      Keep
                    </button>
                  </div>
                ) : (
                  <button type="button" className="icon-btn" aria-label={`Delete run ${r.name}, ${dateTime(r.created_at)}`} onClick={() => setConfirm(r.id)}>
                    <Trash2 aria-hidden />
                  </button>
                )}
              </li>
            ))}
          </ul>
        )}
      </div>
    </dialog>
  );
}
