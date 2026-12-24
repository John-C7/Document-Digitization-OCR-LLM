import { Download, Redo2, Search, Undo2 } from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';
import { api, type ExportFormat } from '../../api/client';
import type { ReviewOp, Run, Stage } from '../../api/types';
import { CopyButton } from '../../components/CopyButton';
import type { WordRef } from '../../components/PageOverlay';
import { WordInspector } from '../../components/WordInspector';
import { WordPopover, type Anchor } from '../../components/WordPopover';
import { coherenceKey, formatCoherenceTooltip, indexCoherenceEdits, isCoherenceEditActive } from '../../lib/coherence';
import { confClass, pct } from '../../lib/format';
import {
  canRedo,
  canUndo,
  dirtyCount,
  type EditHistoryEntry,
  type HistoryStack,
} from '../../lib/history';

const EXPORTS: { fmt: ExportFormat; label: string; title: string; requiresTables?: boolean }[] = [
  { fmt: 'txt', label: 'TXT', title: 'Plain text' },
  { fmt: 'md', label: 'Markdown', title: 'Markdown' },
  { fmt: 'json', label: 'JSON', title: 'The full run as JSON, with every vote' },
  { fmt: 'alto', label: 'ALTO XML', title: 'ALTO XML with line and word coordinates' },
  { fmt: 'page', label: 'PAGE XML', title: 'PAGE XML for Transkribus or eScriptorium (a zip for several pages)' },
  { fmt: 'pdf', label: 'PDF', title: 'Searchable PDF: the page image with an invisible text layer' },
  { fmt: 'csv', label: 'Tables CSV', title: 'Detected tables exported as CSV', requiresTables: true },
];

interface Props {
  run: Run;
  pageIndex: number;
  selectedLine: number | null;
  onSelectLine: (id: number) => void;
  hot: WordRef | null;
  hotFromHere: boolean;
  onHot: (ref: WordRef | null) => void;
  engines: string[];
  labels: (e: string) => string;
  /** Bumped when the viewer selects a line, so the list scrolls to it. */
  revealToken: number;
  /** Word keys "<page>:<line>:<word>": checked by a person (008), in find matches and the current one (010). */
  reviewed?: Set<string>;
  matches?: Set<string>;
  current?: Set<string>;
  /** Opens the find bar (spec 010); absent while it is open. */
  onFind?: () => void;
  /** Phase 4 workspace props (all optional for backward compatibility). */
  selectedWord?: WordRef | null;
  onSelectWord?: (ref: WordRef | null) => void;
  onRun?: (run: Run) => void;
  stage?: Stage;
  drafts?: Record<string, string>;
  onDraftChange?: (key: string, text: string | null) => void;
  history?: HistoryStack<EditHistoryEntry>;
  onPushHistory?: (entry: EditHistoryEntry) => void;
  onUndo?: () => void;
  onRedo?: () => void;
  onQueueReview?: <T>(runId: string, fn: () => Promise<T>) => Promise<T>;
}

function isValidTable(t: Record<string, unknown>): boolean {
  return typeof t.rows === 'number' && t.rows > 0 && typeof t.cols === 'number' && t.cols > 0;
}

export function Summary({ run }: { run: Run }) {
  const s = run.summary;
  const tableCount = run.pages.reduce(
    (acc, p) => acc + (Array.isArray(p.tables) ? p.tables.filter(isValidTable).length : 0),
    0,
  );
  return (
    <ul className="chips" aria-label="Summary">
      <li className="chip">
        lines <b>{s.lines}</b>
      </li>
      <li className="chip">
        words <b>{s.words}</b>
      </li>
      <li className="chip">
        flagged <b>{s.flagged}</b>
      </li>
      <li className="chip">
        conf. <b>{pct(s.mean_conf, 0)}%</b>
      </li>
      <li className="chip">
        time <b>{s.seconds.toFixed(1)} s</b>
      </li>
      {tableCount > 0 && (
        <li className="chip">
          tables <b>{tableCount}</b>
        </li>
      )}
      {run.review && (
        <li className="chip chip-human">
          checked <b>{run.review.summary.flagged_decided}/{run.review.summary.flagged}</b>
        </li>
      )}
    </ul>
  );
}

export function TranscriptTab(props: Props) {
  const { run, pageIndex, selectedLine, onSelectLine, hot, onRun, onPushHistory, onSelectWord, onQueueReview } = props;
  const page = run.pages[pageIndex];
  // "Final" is what every export writes: the review, then the correction, then the consensus (008)
  const hasFinal = run.correction != null || run.review != null;
  const finalLabel = run.review ? 'Final' : 'Corrected';
  const [view, setView] = useState<'consensus' | 'final'>('final');
  const [localWord, setLocalWord] = useState<WordRef | null>(null);
  const showFinal = view === 'final' && hasFinal;
  const finals = run.final?.[String(pageIndex)] ?? [];
  const coherenceEdits = indexCoherenceEdits(page?.coherence_edits);
  const k = (line: number, word: number) => `${pageIndex}:${line}:${word}`;
  const list = useRef<HTMLOListElement>(null);
  const wrap = useRef<HTMLDivElement>(null);
  const runIdRef = useRef(run.id);
  const [anchor, setAnchor] = useState<Anchor | null>(null);

  useEffect(() => {
    runIdRef.current = run.id;
  }, [run.id]);

  const activeWord = props.selectedWord !== undefined ? props.selectedWord : localWord;
  const setActiveWord = useCallback(
    (ref: WordRef | null) => {
      if (onSelectWord) {
        onSelectWord(ref);
      } else {
        setLocalWord(ref);
      }
    },
    [onSelectWord],
  );

  const drafts = props.drafts ?? {};
  const unsavedCount = dirtyCount(drafts);
  const undoEnabled = Boolean(props.onUndo && props.history && canUndo(props.history));
  const redoEnabled = Boolean(props.onRedo && props.history && canRedo(props.history));
  const hasTables = run.pages.some(
    (p) => Array.isArray(p.tables) && p.tables.some(isValidTable),
  );
  const visibleExports = EXPORTS.filter((x) => !x.requiresTables || hasTables);

  // scroll the selected line into view when the viewer selected it
  useEffect(() => {
    if (!props.revealToken || selectedLine == null) return;
    list.current?.querySelector(`[data-line="${selectedLine}"]`)?.scrollIntoView({
      block: activeWord != null ? 'center' : 'nearest',
    });
  }, [props.revealToken, selectedLine, activeWord]);

  const enter = (ref: WordRef, el: HTMLElement) => {
    const w = wrap.current?.getBoundingClientRect();
    const r = el.getBoundingClientRect();
    if (w) setAnchor({ x: r.left - w.left, y: r.top - w.top, w: r.width, h: r.height });
    props.onHot(ref);
  };
  const leave = () => {
    setAnchor(null);
    props.onHot(null);
  };

  const selectWord = (ref: WordRef, focusEdit = false) => {
    onSelectLine(ref.line);
    setActiveWord(ref);
    if (focusEdit) {
      requestAnimationFrame(() => {
        document.getElementById('inspector-edit-input')?.focus();
      });
    }
  };

  const handleSaveWord = useCallback(
    async (op: ReviewOp, label: string, inverse: ReviewOp) => {
      const targetRunId = run.id;
      const exec = async () => {
        if (runIdRef.current !== targetRunId) return;
        const updated = await api.review(targetRunId, [op]);
        if (runIdRef.current !== targetRunId) return;
        onRun?.(updated);
        onPushHistory?.({
          op,
          inverse,
          label,
          at: new Date().toISOString(),
        });
      };
      if (onQueueReview) {
        await onQueueReview(targetRunId, exec);
      } else {
        await exec();
      }
    },
    [run.id, onRun, onPushHistory, onQueueReview],
  );

  const activeWordExists =
    activeWord != null &&
    page != null &&
    page.lines.some((l) => l.id === activeWord.line && activeWord.word >= 0 && activeWord.word < l.words.length);
  const activeKey = activeWord ? k(activeWord.line, activeWord.word) : '';
  const activeDraft = activeKey && activeKey in drafts ? drafts[activeKey] : undefined;

  const hotWord = hot ? page?.lines.find((l) => l.id === hot.line)?.words[hot.word] : undefined;
  const fullText = showFinal
    ? run.pages
        .map((p) => (run.final?.[String(p.index)] ?? []).map((ws) => ws.filter(Boolean).join(' ')).filter(Boolean).join('\n'))
        .join('\n\n')
    : run.text;

  return (
    <div className="tab-body transcript">
      <Summary run={run} />

      <div className="transcript-tools" role="toolbar" aria-label="Transcript actions">
        {hasFinal && (
          <div className="seg" role="radiogroup" aria-label="Text shown">
            <button type="button" role="radio" aria-checked={!showFinal} onClick={() => setView('consensus')}>
              Consensus
            </button>
            <button type="button" role="radio" aria-checked={showFinal} onClick={() => setView('final')}>
              {finalLabel}
            </button>
          </div>
        )}
        <div className="history-controls" role="group" aria-label="Edit history">
          <button
            type="button"
            className="btn btn-small btn-quiet"
            onClick={props.onUndo}
            disabled={!undoEnabled}
            title="Undo last edit (Ctrl/⌘ Z)"
            aria-label="Undo last edit"
          >
            <Undo2 aria-hidden /> Undo
          </button>
          <button
            type="button"
            className="btn btn-small btn-quiet"
            onClick={props.onRedo}
            disabled={!redoEnabled}
            title="Redo last edit (Ctrl/⌘ Shift Z)"
            aria-label="Redo last edit"
          >
            <Redo2 aria-hidden /> Redo
          </button>
        </div>
        {unsavedCount > 0 && (
          <span className="draft-badge" role="status" aria-live="polite">
            {unsavedCount} unsaved {unsavedCount === 1 ? 'draft' : 'drafts'}
          </span>
        )}
        {props.onFind && (
          <button type="button" className="btn btn-small btn-find" onClick={props.onFind} title="Find in this document (/)">
            <Search aria-hidden /> Find
          </button>
        )}
        <CopyButton text={fullText} label="Copy" className="btn btn-small" />
      </div>

      <div className="transcript-wrap" ref={wrap} onPointerLeave={leave}>
        {page && page.lines.length > 0 ? (
          <ol className="t-lines" ref={list} aria-label={showFinal ? `${finalLabel} lines` : 'Consensus lines'}>
            {page.lines.map((line, li) => {
              const selected = line.id === selectedLine;
              return (
                <li key={line.id} data-line={line.id} className={`t-line${selected ? ' sel' : ''}`}>
                  <button
                    type="button"
                    className="t-line-btn"
                    aria-pressed={selected}
                    aria-label={`Line ${li + 1}, confidence ${pct(line.conf, 0)}%`}
                    onClick={() => onSelectLine(line.id)}
                  >
                    <span className="t-n num" aria-hidden>
                      {li + 1}
                    </span>
                  </button>
                  <p className="t-text" onClick={() => onSelectLine(line.id)}>
                    {line.words.map((w, wi) => {
                      const text = showFinal ? finals[li]?.[wi] ?? w.text : w.text;
                      if (!text) return null; // removed in review, or dropped by the correction
                      const isHot = hot?.line === line.id && hot.word === wi;
                      const isSelected = activeWord?.line === line.id && activeWord.word === wi;
                      const key = k(line.id, wi);
                      const checked = props.reviewed?.has(key);
                      const hasDraft = key in drafts;
                      const rawCohEdit = coherenceEdits.get(coherenceKey(line.id, wi));
                      const cohEdit = isCoherenceEditActive(rawCohEdit, text, showFinal) ? rawCohEdit : undefined;
                      const cls = [
                        'w',
                        showFinal && checked ? 'rev' : `${confClass(w.conf)}${w.flagged ? ' flag' : ''}`,
                        showFinal && text !== w.text ? 'chg' : '',
                        cohEdit ? 'coh' : '',
                        isHot ? 'hot' : '',
                        isSelected ? 'sel-w' : '',
                        hasDraft ? 'has-draft' : '',
                        props.matches?.has(key) ? (props.current?.has(key) ? 'match cur' : 'match') : '',
                      ]
                        .filter(Boolean)
                        .join(' ');
                      const titleParts = [];
                      if (cohEdit) titleParts.push(formatCoherenceTooltip(cohEdit));
                      if (showFinal && text !== w.text) titleParts.push(`was “${w.text}”`);
                      if (hasDraft) titleParts.push('unsaved draft');
                      return (
                        <span key={wi}>
                          <span
                            role="button"
                            tabIndex={0}
                            aria-pressed={isSelected}
                            aria-label={`Word ${text}, confidence ${pct(w.conf, 0)}%${cohEdit ? `, rescored from ${cohEdit.original}` : ''}${hasDraft ? ', unsaved draft' : ''}`}
                            className={cls}
                            title={titleParts.length > 0 ? titleParts.join(' · ') : 'Click to inspect, double-click to edit'}
                            onPointerEnter={(e) => enter({ line: line.id, word: wi }, e.currentTarget)}
                            onPointerLeave={leave}
                            onClick={(e) => {
                              e.stopPropagation();
                              selectWord({ line: line.id, word: wi });
                            }}
                            onDoubleClick={(e) => {
                              e.stopPropagation();
                              selectWord({ line: line.id, word: wi }, true);
                            }}
                            onKeyDown={(e) => {
                              if (e.key === 'Enter' || e.key === ' ') {
                                e.preventDefault();
                                e.stopPropagation();
                                selectWord({ line: line.id, word: wi }, e.key === 'Enter');
                              }
                            }}
                          >
                            {text}
                            {cohEdit && (
                              <span className="coh-badge" aria-hidden="true">
                                c
                              </span>
                            )}
                          </span>{' '}
                        </span>
                      );
                    })}
                  </p>
                </li>
              );
            })}
          </ol>
        ) : (
          <p className="empty-note">No text lines were found on this page.</p>
        )}
        {props.hotFromHere && anchor && hotWord && (
          <WordPopover
            word={hotWord}
            anchor={anchor}
            engines={props.engines}
            labels={props.labels}
          />
        )}
      </div>

      {activeWord && activeWordExists && (
        <WordInspector
          run={run}
          pageIndex={pageIndex}
          lineId={activeWord.line}
          wordIndex={activeWord.word}
          stage={props.stage ?? 'original'}
          labels={props.labels}
          draft={activeDraft}
          onDraftChange={props.onDraftChange ? (text) => props.onDraftChange!(activeKey, text) : undefined}
          onSaveWord={onRun ? handleSaveWord : undefined}
          onClose={() => setActiveWord(null)}
        />
      )}

      <ul className="legend" aria-label="Colours">
        <li>
          <span className="swatch c-high" aria-hidden /> confidence over 0.8
        </li>
        <li>
          <span className="swatch c-mid" aria-hidden /> 0.6–0.8
        </li>
        <li>
          <span className="swatch c-low" aria-hidden /> under 0.6
        </li>
        <li>
          <span className="swatch mark" aria-hidden /> flagged: the only words constrained correction may change
        </li>
        {coherenceEdits.size > 0 && (
          <li>
            <span className="swatch coh" aria-hidden /> coherence rescored
          </li>
        )}
        {run.review && (
          <li>
            <span className="swatch human" aria-hidden /> checked in Review
          </li>
        )}
      </ul>

      <div className="downloads">
        <span className="field-label" id="dl-label">
          <Download size={14} aria-hidden /> Download
        </span>
        <ul className="dl-list" aria-labelledby="dl-label">
          {visibleExports.map((x) => (
            <li key={x.fmt}>
              <a className="btn btn-small" href={api.exportUrl(run.id, x.fmt)} download title={x.title}>
                {x.label}
              </a>
            </li>
          ))}
        </ul>
        <p className="hint">
          Exports use the final text: your review, then the LLM correction, then the consensus.
          {!hasTables && ' Tables CSV appears when tables are detected.'}
        </p>
      </div>
    </div>
  );
}
