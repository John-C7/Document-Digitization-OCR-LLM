import { useEffect, useRef } from 'react';
import type { Run } from '../../api/types';
import type { WordRef } from '../../components/PageOverlay';
import { engineClass } from '../../lib/engines';
import { confClass, pct } from '../../lib/format';
import { lowest } from '../../lib/lines';

interface Props {
  run: Run;
  pageIndex: number;
  selectedLine: number | null;
  onSelectLine: (id: number) => void;
  hot: WordRef | null;
  onHot: (ref: WordRef | null) => void;
  labels: (e: string) => string;
  revealToken: number;
}

/** The ROVER lattice for one line: one column per alignment slot, one row per engine. */
export function EnginesTab({ run, pageIndex, selectedLine, onSelectLine, hot, onHot, labels, revealToken }: Props) {
  const page = run.pages[pageIndex];
  const lines = page?.lines ?? [];
  const line = lines.find((l) => l.id === selectedLine) ?? lowest(lines);
  const engines = run.engines_used;
  const weights = run.options.weights;
  const listRef = useRef<HTMLOListElement>(null);

  useEffect(() => {
    if (!revealToken || selectedLine == null) return;
    listRef.current?.querySelector(`[data-line="${selectedLine}"]`)?.scrollIntoView({ block: 'nearest' });
  }, [revealToken, selectedLine]);

  if (!line) return <p className="empty-note">No text lines were found on this page.</p>;
  const li = lines.indexOf(line);

  return (
    <div className="tab-body engines-tab">
      <div className="lattice-layout">
        <ol className="line-list" ref={listRef} aria-label="Lines">
          {lines.map((l, i) => (
            <li key={l.id} data-line={l.id}>
              <button
                type="button"
                className={`line-pick${l.id === line.id ? ' on' : ''}`}
                aria-pressed={l.id === line.id}
                onClick={() => onSelectLine(l.id)}
                title={l.text}
              >
                <span className="lp-n num">{i + 1}</span>
                <span className={`lp-bar ${confClass(l.conf)}`} aria-hidden>
                  <span style={{ width: `${Math.max(4, l.conf * 100)}%` }} />
                </span>
                <span className="lp-conf num">{pct(l.conf, 0)}</span>
                <span className="visually-hidden">% confidence: {l.text}</span>
              </button>
            </li>
          ))}
        </ol>

        <div className="lattice-main">
          <h3 className="sub-title">
            Line {li + 1} <span className="muted-note">· confidence {pct(line.conf, 0)}%</span>
          </h3>
          <div className="lattice-scroll" tabIndex={0} role="region" aria-label={`Vote lattice for line ${li + 1}`}>
            <table className="lattice">
              <caption className="visually-hidden">
                Each column is an alignment slot. Rows show what each engine read in the slot; the last row is the consensus.
              </caption>
              <thead>
                <tr>
                  <th scope="col" className="lat-engine">
                    <span className="visually-hidden">Engine</span>
                  </th>
                  {line.words.map((_, i) => (
                    <th key={i} scope="col" className="lat-slot num">
                      {i + 1}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {engines.map((e) => {
                  const silent = (weights[e] ?? 1) === 0;
                  return (
                    <tr key={e} className={engineClass(e)}>
                      <th scope="row" className="lat-engine">
                        <span className={`eng-dot ${engineClass(e)}`} aria-hidden />
                        {labels(e)}
                        {silent && <span className="muted-note"> w0</span>}
                      </th>
                      {line.words.map((w, i) => {
                        const voted = e in w.votes;
                        const v = w.votes[e];
                        const agrees = w.support.includes(e);
                        const isHot = hot?.line === line.id && hot.word === i;
                        return (
                          <td
                            key={i}
                            className={`lat-cell${agrees ? ' agree' : ''}${!voted ? ' silent' : ''}${isHot ? ' hot' : ''}`}
                            onPointerEnter={() => onHot({ line: line.id, word: i })}
                            onPointerLeave={() => onHot(null)}
                          >
                            {!voted ? (
                              <span aria-label="no vote">·</span>
                            ) : v == null ? (
                              <span className="null" aria-label="no word here">
                                —
                              </span>
                            ) : (
                              v
                            )}
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
                <tr className="lat-consensus">
                  <th scope="row" className="lat-engine">
                    Consensus
                  </th>
                  {line.words.map((w, i) => {
                    const isHot = hot?.line === line.id && hot.word === i;
                    return (
                      <td
                        key={i}
                        className={`lat-cell ${confClass(w.conf)}${w.conf < 0.6 ? ' warn' : ''}${isHot ? ' hot' : ''}`}
                        onPointerEnter={() => onHot({ line: line.id, word: i })}
                        onPointerLeave={() => onHot(null)}
                      >
                        <span className="lat-word">{w.text}</span>
                        <span className="lat-conf num">{pct(w.conf, 0)}</span>
                      </td>
                    );
                  })}
                </tr>
              </tbody>
            </table>
          </div>
          <ul className="legend lattice-legend">
            <li>
              <span className="lat-key agree e-paddle" aria-hidden /> agrees with the winner (engine colour)
            </li>
            <li>
              <span className="lat-key warn" aria-hidden /> winner under 0.6
            </li>
            <li>
              <span className="mono" aria-hidden>
                —
              </span>{' '}
              no word here
            </li>
            <li>
              <span className="mono" aria-hidden>
                ·
              </span>{' '}
              not voting (weight 0)
            </li>
          </ul>
        </div>
      </div>

      <h3 className="sub-title">Full readings</h3>
      <table className="booktabs readings-table">
        <thead>
          <tr>
            <th scope="col">Engine</th>
            <th scope="col">Reading</th>
            <th scope="col" className="n">
              Conf.
            </th>
          </tr>
        </thead>
        <tbody>
          {engines.map((e) => {
            const h = line.hypotheses[e];
            return (
              <tr key={e}>
                <th scope="row">
                  <span className={`eng-dot ${engineClass(e)}`} aria-hidden />
                  {labels(e)}
                </th>
                <td className="mono reading">{h?.text ? h.text : <span className="muted-note">(no text)</span>}</td>
                <td className="n">{h?.conf == null ? '–' : pct(h.conf, 0)}</td>
              </tr>
            );
          })}
          <tr className="midrule">
            <th scope="row">
              <strong>Consensus</strong>
            </th>
            <td className="reading">
              <strong>{line.text}</strong>
            </td>
            <td className="n">
              <strong>{pct(line.conf, 0)}</strong>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  );
}
