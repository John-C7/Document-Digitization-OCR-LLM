import { Download, Search } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { api, type ExportFormat } from '../../api/client';
import type { Run } from '../../api/types';
import { CopyButton } from '../../components/CopyButton';
import type { WordRef } from '../../components/PageOverlay';
import { WordPopover, type Anchor } from '../../components/WordPopover';
import { confClass, pct } from '../../lib/format';

const EXPORTS: { fmt: ExportFormat; label: string; title: string }[] = [
  { fmt: 'txt', label: 'TXT', title: 'Plain text' },
  { fmt: 'md', label: 'Markdown', title: 'Markdown' },
  { fmt: 'json', label: 'JSON', title: 'The full run as JSON, with every vote' },
  { fmt: 'alto', label: 'ALTO XML', title: 'ALTO XML with line and word coordinates' },
  { fmt: 'page', label: 'PAGE XML', title: 'PAGE XML for Transkribus or eScriptorium (a zip for several pages)' },
  { fmt: 'pdf', label: 'PDF', title: 'Searchable PDF: the page image with an invisible text layer' },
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
}

export function Summary({ run }: { run: Run }) {
  const s = run.summary;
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
        mean conf. <b>{pct(s.mean_conf, 0)}%</b>
      </li>
      <li className="chip">
        time <b>{s.seconds.toFixed(1)} s</b>
      </li>
      {run.review && (
        <li className="chip chip-human">
          checked <b>{run.review.summary.flagged_decided}/{run.review.summary.flagged}</b>
        </li>
      )}
    </ul>
  );
}

export function TranscriptTab(props: Props) {
  const { run, pageIndex, selectedLine, onSelectLine, hot } = props;
  const page = run.pages[pageIndex];
  // "Final" is what every export writes: the review, then the correction, then the consensus (008)
  const hasFinal = run.correction != null || run.review != null;
  const finalLabel = run.review ? 'Final' : 'Corrected';
  const [view, setView] = useState<'consensus' | 'final'>('final');
  const showFinal = view === 'final' && hasFinal;
  const finals = run.final?.[String(pageIndex)] ?? [];
  const k = (line: number, word: number) => `${pageIndex}:${line}:${word}`;
  const list = useRef<HTMLOListElement>(null);
  const wrap = useRef<HTMLDivElement>(null);
  const [anchor, setAnchor] = useState<Anchor | null>(null);

  // scroll the selected line into view when the viewer selected it
  useEffect(() => {
    if (!props.revealToken || selectedLine == null) return;
    list.current?.querySelector(`[data-line="${selectedLine}"]`)?.scrollIntoView({ block: 'nearest' });
  }, [props.revealToken, selectedLine]);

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

  const hotWord = hot ? page?.lines.find((l) => l.id === hot.line)?.words[hot.word] : undefined;
  const fullText = showFinal
    ? run.pages
        .map((p) => (run.final?.[String(p.index)] ?? []).map((ws) => ws.filter(Boolean).join(' ')).filter(Boolean).join('\n'))
        .join('\n\n')
    : run.text;

  return (
    <div className="tab-body transcript">
      <Summary run={run} />

      <div className="transcript-tools">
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
                      const key = k(line.id, wi);
                      const checked = props.reviewed?.has(key);
                      const cls = [
                        'w',
                        showFinal && checked ? 'rev' : `${confClass(w.conf)}${w.flagged ? ' flag' : ''}`,
                        showFinal && text !== w.text ? 'chg' : '',
                        isHot ? 'hot' : '',
                        props.matches?.has(key) ? (props.current?.has(key) ? 'match cur' : 'match') : '',
                      ]
                        .filter(Boolean)
                        .join(' ');
                      return (
                        <span key={wi}>
                          <span
                            className={cls}
                            title={showFinal && text !== w.text ? `was “${w.text}”` : undefined}
                            onPointerEnter={(e) => enter({ line: line.id, word: wi }, e.currentTarget)}
                            onPointerLeave={leave}
                          >
                            {text}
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
          {EXPORTS.map((x) => (
            <li key={x.fmt}>
              <a className="btn btn-small" href={api.exportUrl(run.id, x.fmt)} download title={x.title}>
                {x.label}
              </a>
            </li>
          ))}
        </ul>
        <p className="hint">Exports use the final text: your review, then the LLM correction, then the consensus.</p>
      </div>
    </div>
  );
}
