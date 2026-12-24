import { CircleAlert, LoaderCircle, Search, Square, Trash2, X } from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';
import { api } from '../api/client';
import type { ActiveRun, CollectionSearchHit, RunSummary, SearchMatchLocation } from '../api/types';
import { confClass, dateTime, pct } from '../lib/format';

type SearchMode = 'hybrid' | 'lexical' | 'semantic';

interface Props {
  open: boolean;
  onClose: () => void;
  currentId: string | null;
  onOpenRun: (id: string) => boolean | void;
  onOpenLocation?: (runId: string, loc: SearchMatchLocation) => boolean | void;
  onDeleted: (id: string) => void;
}

export function HistoryDrawer({ open, onClose, currentId, onOpenRun, onOpenLocation, onDeleted }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [runs, setRuns] = useState<(RunSummary | CollectionSearchHit)[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [confirm, setConfirm] = useState<string | null>(null);
  const [q, setQ] = useState('');
  const [mode, setMode] = useState<SearchMode>('hybrid');
  const [onlyCorrected, setOnlyCorrected] = useState(false);
  const [onlyReviewed, setOnlyReviewed] = useState(false);
  const [dateFrom, setDateFrom] = useState('');
  const [dateTo, setDateTo] = useState('');
  const [totalIndexed, setTotalIndexed] = useState<number | null>(null);
  const [active, setActive] = useState<ActiveRun[]>([]);
  const reqIdRef = useRef(0);
  const query = useRef(q);
  useEffect(() => {
    query.current = q;
  }, [q]);

  const useCollectionSearch = Boolean(
    q.trim() || onlyCorrected || onlyReviewed || dateFrom || dateTo || mode !== 'hybrid',
  );

  const load = useCallback(
    (searchQuery: string, signal?: AbortSignal) => {
      const myReq = ++reqIdRef.current;
      setError(null);
      if (useCollectionSearch) {
        api
          .search(
            {
              q: searchQuery,
              mode,
              corrected: onlyCorrected ? true : undefined,
              reviewed: onlyReviewed ? true : undefined,
              date_from: dateFrom || undefined,
              date_to: dateTo || undefined,
            },
            signal,
          )
          .then((res) => {
            if (reqIdRef.current !== myReq) return;
            setRuns(res.results);
            setTotalIndexed(res.total_indexed);
          })
          .catch((ex: Error) => {
            if (reqIdRef.current !== myReq || ex.name === 'AbortError') return;
            setError(ex.message);
          });
      } else {
        setTotalIndexed(null);
        api
          .runs('', signal)
          .then((list) => {
            if (reqIdRef.current !== myReq) return;
            setRuns(list);
          })
          .catch((ex: Error) => {
            if (reqIdRef.current !== myReq || ex.name === 'AbortError') return;
            setError(ex.message);
          });
      }
    },
    [useCollectionSearch, mode, onlyCorrected, onlyReviewed, dateFrom, dateTo],
  );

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
    const ac = new AbortController();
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
          else if (had) load(query.current, ac.signal); // the last one finished: show it in the list
          had = a.length > 0;
        })
        .catch(() => undefined);
    void tick();
    return () => {
      stop = true;
      ac.abort();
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
        <div className="history-filters" aria-label="Search options">
          <div className="seg" role="radiogroup" aria-label="Search mode">
            {(['hybrid', 'lexical', 'semantic'] as const).map((m) => (
              <button
                key={m}
                type="button"
                role="radio"
                aria-checked={mode === m}
                onClick={() => setMode(m)}
              >
                {m[0].toUpperCase() + m.slice(1)}
              </button>
            ))}
          </div>
          <div className="history-filter-row">
            <label className="history-chip-toggle">
              <input type="checkbox" checked={onlyCorrected} onChange={(e) => setOnlyCorrected(e.target.checked)} />
              Corrected
            </label>
            <label className="history-chip-toggle">
              <input type="checkbox" checked={onlyReviewed} onChange={(e) => setOnlyReviewed(e.target.checked)} />
              Reviewed
            </label>
            {(onlyCorrected || onlyReviewed || dateFrom || dateTo || mode !== 'hybrid' || q.trim()) && (
              <button
                type="button"
                className="btn btn-small btn-quiet history-clear-btn"
                onClick={() => {
                  setQ('');
                  setMode('hybrid');
                  setOnlyCorrected(false);
                  setOnlyReviewed(false);
                  setDateFrom('');
                  setDateTo('');
                }}
              >
                Clear filters
              </button>
            )}
          </div>
          <div className="history-filter-row">
            <label className="history-date">
              <span>From</span>
              <input type="date" value={dateFrom} onChange={(e) => setDateFrom(e.target.value)} aria-label="From date" />
            </label>
            <label className="history-date">
              <span>To</span>
              <input type="date" value={dateTo} onChange={(e) => setDateTo(e.target.value)} aria-label="To date" />
            </label>
          </div>
          {totalIndexed != null && (
            <p className="hint history-count">
              Searched {totalIndexed} indexed {totalIndexed === 1 ? 'document' : 'documents'} ({mode}).
            </p>
          )}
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
        {runs && runs.length === 0 && (
          <p className="empty-note">
            {q.trim()
              ? `No run contains “${q.trim()}”.`
              : useCollectionSearch
                ? 'No runs match these filters.'
                : 'No runs yet.'}
          </p>
        )}
        {runs && runs.length > 0 && (
          <ul className="history-list">
            {runs.map((r) => (
              <li key={r.id} className={`history-item${r.id === currentId ? ' current' : ''}`}>
                <div className="history-row-main">
                  <button
                    type="button"
                    className="history-open"
                    onClick={() => {
                      if (onOpenRun(r.id) !== false) onClose();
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
                </div>
                {'locations' in r && r.locations.length > 0 && onOpenLocation && (
                  <div className="history-locations" aria-label="Match locations">
                    {r.locations.slice(0, 3).map((loc, idx) => (
                      <button
                        key={`${r.id}-${loc.page}-${loc.line_id ?? 'x'}-${loc.word_index ?? 'x'}-${idx}`}
                        type="button"
                        className="btn btn-small btn-quiet"
                        onClick={() => {
                          if (onOpenLocation(r.id, loc) !== false) onClose();
                        }}
                      >
                        Page {loc.page + 1} · Line {loc.li + 1}
                      </button>
                    ))}
                  </div>
                )}
              </li>
            ))}
          </ul>
        )}
      </div>
    </dialog>
  );
}
