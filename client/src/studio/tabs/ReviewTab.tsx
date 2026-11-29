import { Check, ChevronLeft, ChevronRight, CircleAlert, Delete, LoaderCircle, PartyPopper, RotateCcw, Undo2 } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { api, ApiError } from '../../api/client';
import type { ReviewOp, Run, Stage } from '../../api/types';
import { engineClass } from '../../lib/engines';
import { pct } from '../../lib/format';
import {
  addrKey,
  describe,
  finalWord,
  nextUndecided,
  optionsFor,
  progress,
  reviewQueue,
  type WordAddr,
} from '../../lib/review';
import { WordCrop } from '../WordCrop';

interface Props {
  run: Run;
  stage: Stage;
  onRun: (run: Run) => void;
  /** The word being checked, shared with the viewer (which follows it). */
  focus: WordAddr | null;
  onFocus: (a: WordAddr | null) => void;
  labels: (e: string) => string;
}

const KEYS: [string, string][] = [
  ['Enter', 'confirm'],
  ['1–5', 'pick'],
  ['E', 'edit'],
  ['⌫', 'remove'],
  ['J / →', 'next'],
  ['K / ←', 'previous'],
  ['U', 'undo'],
];

// keys meant for something else: a text field, the viewer (arrows pan), the tab list (arrows switch), a dialog
const typing = (t: EventTarget | null) =>
  t instanceof HTMLElement &&
  (t.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(t.tagName) || !!t.closest('.viewport, dialog, [role="tablist"]'));

export function ReviewTab({ run, stage, onRun, focus, onFocus, labels }: Props) {
  const [all, setAll] = useState(false);
  const queue = useMemo(() => reviewQueue(run, all), [run, all]);
  const decisions = useMemo(() => run.review?.decisions ?? {}, [run.review]);
  const index = focus ? queue.findIndex((a) => addrKey(a) === addrKey(focus)) : -1;
  const cur = index >= 0 ? queue[index] : null;
  // what's typed in the field, for the word it was typed for (moving on starts from that word's text)
  const [typed, setTyped] = useState<{ key: string; text: string } | null>(null);
  const [saving, setSaving] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [status, setStatus] = useState('');
  const [confirmDiscard, setConfirmDiscard] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const p = progress(run);

  // open on the first word not yet checked
  useEffect(() => {
    if (cur || !queue.length) return;
    const first = nextUndecided(queue, decisions, -1);
    onFocus(queue[first >= 0 ? first : 0]);
  }, [cur, queue, decisions, onFocus]);

  const current = cur ? finalWord(run, cur) : '';
  const curKey = cur ? addrKey(cur) : '';
  const draft = typed && typed.key === curKey ? typed.text : current;
  const setDraft = (text: string) => setTyped({ key: curKey, text });

  const go = useCallback(
    (dir: 1 | -1) => {
      if (!queue.length) return;
      const i = index < 0 ? 0 : (index + dir + queue.length) % queue.length;
      onFocus(queue[i]);
    },
    [index, queue, onFocus],
  );

  const save = useCallback(
    async (op: Omit<ReviewOp, 'page' | 'line' | 'word'>, advance = true) => {
      if (!cur) return;
      const at = cur;
      setError(null);
      if (advance) {
        // move on at once; the decision is saved behind the scenes and undone in the panel if it fails
        const pending = { ...decisions, [addrKey(at)]: { action: 'accept' as const, text: '', at: '' } };
        const next = nextUndecided(queue, pending, index);
        if (next >= 0) onFocus(queue[next]);
      }
      setSaving((n) => n + 1);
      try {
        const updated = await api.review(run.id, [{ page: at.page, line: at.line, word: at.word, ...op }]);
        onRun(updated);
        const said = describe(updated, at);
        setStatus(`${said === 'Not checked yet' ? 'Undone' : said}. ${progress(updated).checked} of ${progress(updated).flagged} flagged words checked.`);
      } catch (ex) {
        setError(`Couldn't save the decision on “${finalWord(run, at) || '(removed)'}”: ${ex instanceof ApiError || ex instanceof Error ? ex.message : String(ex)}`);
        onFocus(at);
      } finally {
        setSaving((n) => n - 1);
      }
    },
    [cur, decisions, queue, index, onFocus, run, onRun],
  );

  const choose = useCallback(
    (text: string) => {
      if (!cur) return;
      const t = text.trim().replace(/\s+/g, ' ');
      setTyped(null);
      void save(t === current ? { action: 'accept' } : { action: 'edit', text: t });
    },
    [cur, current, save],
  );

  const options = useMemo(
    () => (cur ? optionsFor(run, cur, run.options.weights as Record<string, number>).slice(0, 5) : []),
    [run, cur],
  );

  // keyboard: only while the Review tab is open, and not while typing elsewhere
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey || typing(e.target) || !cur) return;
      // Enter on a focused button or link activates it; don't also confirm the word
      if (e.key === 'Enter' && e.target instanceof HTMLElement && e.target.closest('button, a')) return;
      const n = Number(e.key);
      const act: Record<string, () => void> = {
        Enter: () => void save({ action: 'accept' }),
        e: () => input.current?.select(),
        E: () => input.current?.select(),
        Backspace: () => void save({ action: 'edit', text: '' }),
        Delete: () => void save({ action: 'edit', text: '' }),
        j: () => go(1),
        ArrowRight: () => go(1),
        k: () => go(-1),
        ArrowLeft: () => go(-1),
        u: () => void save({ action: 'clear' }, false),
        U: () => void save({ action: 'clear' }, false),
      };
      const fn = n >= 1 && n <= options.length ? () => choose(options[n - 1].text) : act[e.key];
      if (fn) {
        e.preventDefault();
        fn();
      }
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [cur, options, save, choose, go]);

  const discard = async () => {
    try {
      onRun(await api.clearReview(run.id));
      setConfirmDiscard(false);
      setStatus('Review discarded.');
    } catch (ex) {
      setError(ex instanceof Error ? ex.message : String(ex));
    }
  };

  const page = cur ? run.pages[cur.page] : null;
  const line = cur && page ? page.lines[cur.li] : null;
  const word = cur && line ? line.words[cur.word] : null;
  const finals = cur ? run.final[String(cur.page)]?.[cur.li] ?? [] : [];
  const done = p.flagged > 0 && p.checked === p.flagged;
  const decided = cur ? decisions[addrKey(cur)] : undefined;

  return (
    <div className="tab-body review-tab">
      <div className="review-head">
        <div className="review-progress">
          <p>
            <strong className="num">{p.checked}</strong> of <span className="num">{p.flagged}</span> flagged words checked
            {p.changed > 0 && (
              <span className="hint">
                {' '}
                · {p.changed} changed
              </span>
            )}
            {saving > 0 && <LoaderCircle className="spin inline-icon" aria-label="Saving" />}
          </p>
          <div
            className="meter"
            role="progressbar"
            aria-valuemin={0}
            aria-valuemax={p.flagged}
            aria-valuenow={p.checked}
            aria-label="Flagged words checked"
          >
            <span style={{ width: `${p.flagged ? (100 * p.checked) / p.flagged : 0}%` }} />
          </div>
        </div>
        <div className="seg" role="radiogroup" aria-label="Words to check">
          <button type="button" role="radio" aria-checked={!all} onClick={() => setAll(false)}>
            Flagged
          </button>
          <button type="button" role="radio" aria-checked={all} onClick={() => setAll(true)}>
            All words
          </button>
        </div>
      </div>

      {done && !all && (
        <div className="notice ok" role="status">
          <PartyPopper aria-hidden />
          <p>
            Every flagged word is checked. The exports now use your text; switch to <em>All words</em> to read the rest.
          </p>
        </div>
      )}

      {!queue.length ? (
        <div className="notice">
          <Check aria-hidden />
          <p>
            No flagged words: every word won a clear vote.{' '}
            <button type="button" className="linklike" onClick={() => setAll(true)}>
              Check all words
            </button>{' '}
            to proofread anyway.
          </p>
        </div>
      ) : (
        cur &&
        page &&
        line &&
        word && (
          <section className="review-card" aria-labelledby="review-word">
            <header className="review-card-head">
              <span className="hint num">
                Word {index + 1} of {queue.length}
                {run.pages.length > 1 ? ` · page ${cur.page + 1}` : ''} · line {cur.li + 1}
              </span>
              <span className={`review-state${decided ? ' done' : ''}`}>
                {decided && <Check aria-hidden />} {describe(run, cur)}
              </span>
            </header>

            <WordCrop
              page={page}
              src={page.images[stage] ?? page.images.original}
              word={word.box}
              line={line.box}
              label={`The word on the page (read as “${current || 'nothing'}”)`}
            />

            <p className="review-context" aria-label="The line">
              {finals.map((t, wi) => (
                  <span key={wi}>
                    <button
                      type="button"
                      className={`ctx-w${wi === cur.word ? ' cur' : ''}${decisions[addrKey({ ...cur, word: wi })] ? ' rev' : ''}${line.words[wi]?.flagged ? ' flag' : ''}${t ? '' : ' gone'}`}
                      title={t ? undefined : `removed (was “${line.words[wi]?.text}”)`}
                      onClick={() => {
                        const a = { ...cur, word: wi };
                        if (!all && !line.words[wi]?.flagged) setAll(true);
                        onFocus(a);
                      }}
                      aria-current={wi === cur.word ? 'true' : undefined}
                    >
                      {t || line.words[wi]?.text}
                    </button>{' '}
                  </span>
              ))}
            </p>

            <h3 id="review-word" className="review-word">
              {current ? <span lang="en">{current}</span> : <span className="hint">(no word)</span>}
              <span className="hint num"> · vote share {pct(word.conf, 0)}%</span>
            </h3>

            <ol className="review-options" aria-label="Readings">
              {options.map((o, i) => (
                <li key={`${o.text}-${i}`}>
                  <button type="button" className={`review-opt${o.current ? ' current' : ''}`} onClick={() => choose(o.text)}>
                    <kbd>{i + 1}</kbd>
                    <span className="review-opt-text">{o.text || <em>no word here</em>}</span>
                    <span className="review-opt-src">
                      {o.sources.map((s) => (
                        <span key={s} className={`src-tag ${s === 'llm' || s === 'you' ? s : engineClass(s)}`}>
                          {s === 'llm' ? 'LLM' : s === 'you' ? 'you' : labels(s)}
                        </span>
                      ))}
                    </span>
                  </button>
                </li>
              ))}
            </ol>

            <form
              className="review-edit"
              onSubmit={(e) => {
                e.preventDefault();
                choose(draft);
                input.current?.blur();
              }}
            >
              <label className="field-label" htmlFor="review-input">
                Or type it <kbd>E</kbd>
              </label>
              <div className="review-edit-row">
                <input
                  ref={input}
                  id="review-input"
                  value={draft}
                  maxLength={100}
                  spellCheck={false}
                  autoComplete="off"
                  onChange={(e) => setDraft(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Escape') {
                      setDraft(current);
                      e.currentTarget.blur();
                    }
                  }}
                />
                <button type="submit" className="btn btn-primary">
                  <Check aria-hidden /> {draft.trim() === current ? 'Confirm' : 'Save'}
                </button>
              </div>
            </form>

            <div className="review-actions">
              <button type="button" className="btn btn-small btn-quiet" onClick={() => go(-1)} aria-label="Previous word (K)">
                <ChevronLeft aria-hidden /> Previous
              </button>
              <button type="button" className="btn btn-small btn-quiet" onClick={() => void save({ action: 'edit', text: '' })}>
                <Delete aria-hidden /> Remove
              </button>
              <button type="button" className="btn btn-small btn-quiet" onClick={() => void save({ action: 'clear' }, false)} disabled={!decided}>
                <Undo2 aria-hidden /> Undo
              </button>
              <button type="button" className="btn btn-small btn-quiet" onClick={() => go(1)} aria-label="Next word (J)">
                Next <ChevronRight aria-hidden />
              </button>
            </div>
          </section>
        )
      )}

      {error && (
        <div className="notice error" role="alert">
          <CircleAlert aria-hidden />
          <p>{error}</p>
        </div>
      )}
      <p className="visually-hidden" aria-live="polite">
        {status}
      </p>

      <ul className="shortcut-list" aria-label="Keyboard shortcuts">
        {KEYS.map(([k, what]) => (
          <li key={k}>
            <kbd>{k}</kbd> {what}
          </li>
        ))}
      </ul>

      {run.review && (
        <div className="review-foot">
          {confirmDiscard ? (
            <>
              <span className="hint">Discard all {p.decided} decisions?</span>
              <button type="button" className="btn btn-small btn-danger" onClick={() => void discard()}>
                Discard
              </button>
              <button type="button" className="btn btn-small btn-quiet" onClick={() => setConfirmDiscard(false)}>
                Keep
              </button>
            </>
          ) : (
            <button type="button" className="btn btn-small btn-quiet" onClick={() => setConfirmDiscard(true)}>
              <RotateCcw aria-hidden /> Discard the review
            </button>
          )}
        </div>
      )}
    </div>
  );
}
