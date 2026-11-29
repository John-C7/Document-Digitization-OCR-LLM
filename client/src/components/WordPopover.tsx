import { Check } from 'lucide-react';
import { useLayoutEffect, useRef, useState } from 'react';
import type { Word } from '../api/types';
import { engineClass } from '../lib/engines';
import { confClass, pct } from '../lib/format';

export interface Anchor {
  /** Anchor rectangle in the coordinates of the popover's offset parent. */
  x: number;
  y: number;
  w: number;
  h: number;
}

interface Props {
  word: Word;
  anchor: Anchor;
  /** Engines in display order (the run's engines_used). */
  engines: string[];
  labels: (name: string) => string;
  id?: string;
}

/** A word's consensus, its confidence and each engine's vote. */
export function WordPopover({ word, anchor, engines, labels, id }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState<{ left: number; top: number } | null>(null);

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const { offsetWidth: pw, offsetHeight: ph } = el;
    const boundsW = (el.offsetParent as HTMLElement | null)?.clientWidth ?? window.innerWidth;
    const gap = 8;
    let left = anchor.x + anchor.w / 2 - pw / 2;
    left = Math.max(4, Math.min(left, boundsW - pw - 4));
    let top = anchor.y - ph - gap;
    if (top < 4) top = anchor.y + anchor.h + gap; // no room above: go below
    setPos({ left, top });
  }, [anchor.x, anchor.y, anchor.w, anchor.h, word]);

  const voters = engines.filter((e) => e in word.votes);
  const silent = engines.filter((e) => !(e in word.votes));

  return (
    <div
      ref={ref}
      id={id}
      role="tooltip"
      className={`popover ${confClass(word.conf)}`}
      style={{ left: pos?.left ?? -9999, top: pos?.top ?? -9999 }}
    >
      <div className="pv-head">
        <span className="pv-word">{word.text || '—'}</span>
        <span className="pv-conf num">{pct(word.conf, 0)}%</span>
      </div>
      <table>
        <tbody>
          {voters.map((e) => {
            const v = word.votes[e];
            const won = word.support.includes(e);
            return (
              <tr key={e}>
                <td className="e">
                  <span className={`eng-dot ${engineClass(e)}`} aria-hidden />
                  {labels(e)}
                </td>
                <td className="v">{v == null ? <span style={{ color: 'var(--muted)' }}>— (no word)</span> : v}</td>
                <td className="s">{won ? <Check size={14} aria-label="won the vote" /> : null}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="pv-foot">
        {word.flagged ? 'Flagged: under 0.6, so constrained correction may change it.' : 'Confidence is the winning share of the vote.'}
        {silent.length > 0 && ` ${silent.map(labels).join(', ')}: no vote (weight 0).`}
      </p>
    </div>
  );
}
