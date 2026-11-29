import { useRef, useState } from 'react';
import type { Run } from '../../api/types';
import teaserJson from '../../data/teaser.json';
import { engineClass, engineLabel } from '../../lib/engines';
import { confClass, pct } from '../../lib/format';
import { PageOverlay, type WordRef } from '../PageOverlay';
import { WordPopover, type Anchor } from '../WordPopover';

const run = teaserJson as unknown as Run;

/** Figure 1: a real run (exported by `make teaser`), not typed by hand. */
export function Teaser() {
  const page = run.pages[0];
  const line = page.lines[0];
  const wrap = useRef<HTMLDivElement>(null);
  const [hot, setHot] = useState<{ ref: WordRef; anchor: Anchor } | null>(null);

  const enter = (ref: WordRef, el: Element) => {
    const box = wrap.current?.getBoundingClientRect();
    const r = el.getBoundingClientRect();
    if (!box) return;
    setHot({ ref, anchor: { x: r.left - box.left, y: r.top - box.top, w: r.width, h: r.height } });
  };

  const hotWord = hot ? page.lines.find((l) => l.id === hot.ref.line)?.words[hot.ref.word] : undefined;
  const weights = run.options.weights;
  const engines = run.engines_used;

  return (
    <figure className="figure teaser" aria-labelledby="fig1-cap">
      <div className="figure-body">
        <div className="teaser-image" ref={wrap} onPointerLeave={() => setHot(null)}>
          <img src={page.images.original} width={page.width} height={page.height} alt={`Handwritten line reading “${run.ground_truth?.trim() ?? line.text}”`} />
          <PageOverlay
            page={page}
            showLines={false}
            hot={hot?.ref ?? null}
            onWordEnter={enter}
            onWordLeave={() => setHot(null)}
          />
          {hot && hotWord && (
            <WordPopover
              word={hotWord}
              anchor={hot.anchor}
              engines={engines}
              labels={engineLabel}
            />
          )}
        </div>

        <div className="table-wrap">
          <table className="booktabs readings">
            <caption className="visually-hidden">Each engine's reading of the line and the ROVER consensus</caption>
            <thead>
              <tr>
                <th scope="col">Reader</th>
                <th scope="col">Reading</th>
                <th scope="col" className="n">
                  Conf.
                </th>
              </tr>
            </thead>
            <tbody>
              {engines.map((e) => {
                const h = line.hypotheses[e];
                const noVote = (weights[e] ?? 1) === 0;
                return (
                  <tr key={e}>
                    <th scope="row">
                      <span className={`eng-dot ${engineClass(e)}`} aria-hidden />
                      {engineLabel(e)}
                      {noVote && <span className="muted-note"> · weight 0</span>}
                    </th>
                    <td className="mono reading">{h?.text ? h.text : <span className="muted-note">(no text)</span>}</td>
                    <td className="n">{h?.conf == null ? '–' : pct(h.conf, 0)}</td>
                  </tr>
                );
              })}
              <tr className="midrule consensus">
                <th scope="row">
                  <strong>ROVER consensus</strong>
                </th>
                <td className="reading">
                  {line.words.map((w, i) => (
                    <span key={i}>
                      <span
                        className={`w ${confClass(w.conf)}${w.flagged ? ' flag' : ''}${hot?.ref.word === i ? ' hot' : ''}`}
                        title={`${w.text}: confidence ${pct(w.conf, 0)}%`}
                      >
                        {w.text}
                      </span>{' '}
                    </span>
                  ))}
                </td>
                <td className="n">{pct(line.conf, 0)}</td>
              </tr>
              {run.ground_truth && (
                <tr>
                  <th scope="row" className="muted-note">
                    Ground truth
                  </th>
                  <td className="mono reading muted-note">{run.ground_truth.trim()}</td>
                  <td className="n" />
                </tr>
              )}
            </tbody>
          </table>
        </div>
        <ul className="legend fig-legend" aria-label="Confidence colours">
          <li>
            <span className="swatch c-high" aria-hidden /> over 0.8
          </li>
          <li>
            <span className="swatch c-mid" aria-hidden /> 0.6–0.8
          </li>
          <li>
            <span className="swatch c-low" aria-hidden /> under 0.6
          </li>
          <li>
            <span className="swatch mark" aria-hidden /> flagged (may be corrected)
          </li>
        </ul>
      </div>
      <figcaption id="fig1-cap">
        <strong>Figure 1.</strong> One line, four readers, one vote. Word boxes come from the detector and are tinted by ROVER
        confidence (the share of the weighted vote the winning word received); hover a box to see each engine's vote. Below,
        each engine's full reading next to the consensus.{' '}
        {run.metrics && (
          <>
            On this line the consensus has a CER of {pct(run.metrics.consensus.cer)}%.
          </>
        )}{' '}
        Confidence is a percentage; engines without a confidence show –.
      </figcaption>
    </figure>
  );
}
