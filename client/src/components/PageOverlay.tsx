import type { Page } from '../api/types';
import { confClass } from '../lib/format';

export interface WordRef {
  line: number; // line id
  word: number; // index in line.words
}

interface Props {
  page: Page;
  showLines?: boolean;
  showWords?: boolean;
  showConf?: boolean;
  selectedLine?: number | null;
  hot?: WordRef | null;
  onWordEnter?: (ref: WordRef, el: SVGRectElement) => void;
  onWordLeave?: () => void;
  onLineClick?: (lineId: number) => void;
  className?: string;
  /** The word being proofread (spec 008): drawn on top, whatever the other overlays. */
  focus?: WordRef | null;
  /** Keys "<page>:<line>:<word>" of words a person checked. */
  reviewed?: Set<string>;
  /** Keys of words in find matches (spec 010), and of the current match. */
  matches?: Set<string>;
  current?: Set<string>;
}

/** Line quads and word boxes over a page image, in the page's natural pixel coordinates.
 *  The SVG's viewBox is the page size, so it scales with whatever box the image is drawn in. */
export function PageOverlay({
  page,
  showLines = true,
  showWords = true,
  showConf = true,
  selectedLine = null,
  hot = null,
  onWordEnter,
  onWordLeave,
  onLineClick,
  className = 'overlay',
  focus = null,
  reviewed,
  matches,
  current,
}: Props) {
  const key = (line: number, word: number) => `${page.index}:${line}:${word}`;
  const marked = page.lines.flatMap((line) =>
    line.words.map((w, i) => ({ line, w, i, k: key(line.id, i) })).filter(({ w, i, k }) =>
      w.box && (matches?.has(k) || (focus?.line === line.id && focus.word === i))),
  );
  return (
    <svg
      className={className}
      viewBox={`0 0 ${page.width} ${page.height}`}
      preserveAspectRatio="none"
      aria-hidden="true"
      focusable="false"
    >
      {/* line quads first, so no line's polygon covers another line's words */}
      <g className="ov-lines">
        {page.lines.map((line) => {
          const selected = line.id === selectedLine;
          const points = (line.quad?.length ? line.quad : boxQuad(line.box)).map((p) => `${p[0]},${p[1]}`).join(' ');
          return (
            <polygon
              key={line.id}
              points={points}
              className={`${showLines || selected ? 'ov-quad' : 'ov-hit'}${selected ? ' sel' : ''}`}
              onClick={() => onLineClick?.(line.id)}
            />
          );
        })}
      </g>
      {showWords && (
        <g className="ov-words">
          {page.lines.map((line) =>
            line.words.map((w, i) => {
              if (!w.box) return null;
              const [x0, y0, x1, y1] = w.box;
              const isHot = hot?.line === line.id && hot.word === i;
              return (
                <rect
                  key={`${line.id}-${i}`}
                  data-line={line.id}
                  x={x0}
                  y={y0}
                  width={Math.max(1, x1 - x0)}
                  height={Math.max(1, y1 - y0)}
                  rx={Math.min(6, (y1 - y0) / 8)}
                  className={`ov-word ${showConf ? confClass(w.conf) : 'plain'}${w.flagged && showConf ? ' flag' : ''}${isHot ? ' hot' : ''}${reviewed?.has(key(line.id, i)) ? ' rev' : ''}`}
                  onPointerEnter={(e) => onWordEnter?.({ line: line.id, word: i }, e.currentTarget)}
                  onPointerLeave={() => onWordLeave?.()}
                  onClick={() => onLineClick?.(line.id)}
                />
              );
            }),
          )}
        </g>
      )}
      {marked.length > 0 && (
        <g className="ov-marks">
          {marked.map(({ line, w, i, k }) => {
            const [x0, y0, x1, y1] = w.box!;
            const isFocus = focus?.line === line.id && focus.word === i;
            const pad = Math.max(3, (y1 - y0) * 0.12);
            return (
              <rect
                key={`m-${k}`}
                x={x0 - pad}
                y={y0 - pad}
                width={Math.max(1, x1 - x0) + 2 * pad}
                height={Math.max(1, y1 - y0) + 2 * pad}
                rx={Math.min(8, (y1 - y0) / 6)}
                className={isFocus ? 'ov-focus' : `ov-match${current?.has(k) ? ' cur' : ''}`}
              />
            );
          })}
        </g>
      )}
    </svg>
  );
}

function boxQuad([x0, y0, x1, y1]: [number, number, number, number]): number[][] {
  return [
    [x0, y0],
    [x1, y0],
    [x1, y1],
    [x0, y1],
  ];
}
