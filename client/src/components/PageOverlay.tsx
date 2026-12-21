import { memo, type CSSProperties } from 'react';
import type { Box, Page, Word } from '../api/types';
import { confClass } from '../lib/format';

export interface WordRef {
  line: number; // line id
  word: number; // index in line.words
}

interface Props {
  page: Page;
  showOverlays?: boolean;
  showLines?: boolean;
  showWords?: boolean;
  showConf?: boolean;
  showHeatmap?: boolean;
  selectedLine?: number | null;
  hot?: WordRef | null;
  onWordEnter?: (ref: WordRef, el: SVGRectElement) => void;
  onWordLeave?: () => void;
  onWordClick?: (ref: WordRef) => void;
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

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return Math.min(1, Math.max(0, v));
}

function isValidBox(box: Box | null | undefined): box is Box {
  return (
    box != null &&
    box.length === 4 &&
    box.every((v) => typeof v === 'number' && Number.isFinite(v)) &&
    box[2] > box[0] &&
    box[3] > box[1]
  );
}

function isValidQuad(quad: number[][] | null | undefined): quad is number[][] {
  return (
    Array.isArray(quad) &&
    quad.length >= 3 &&
    quad.every((p) => Array.isArray(p) && p.length >= 2 && Number.isFinite(p[0]) && Number.isFinite(p[1]))
  );
}

function heatmapStyle(w: Word): CSSProperties {
  const risk =
    typeof w.risk_score === 'number' && Number.isFinite(w.risk_score)
      ? clamp01(w.risk_score)
      : 1 - clamp01(w.calibrated_conf ?? w.conf);
  // Green (140deg) for low risk/high confidence -> amber -> red/orange (12deg) for high risk/low confidence.
  const hue = Math.round(140 * (1 - risk) + 12 * risk);
  const fillAlpha = (0.08 + risk * 0.44).toFixed(3);
  const strokeAlpha = (0.3 + risk * 0.65).toFixed(3);
  return {
    '--heat-fill': `hsla(${hue}, 82%, 48%, ${fillAlpha})`,
    '--heat-stroke': `hsla(${hue}, 82%, 42%, ${strokeAlpha})`,
  } as CSSProperties;
}

/** Line quads and word boxes over a page image, in the page's natural pixel coordinates.
 *  The SVG's viewBox is the page size, so it scales with whatever box the image is drawn in. */
export const PageOverlay = memo(function PageOverlay({
  page,
  showOverlays = true,
  showLines = true,
  showWords = true,
  showConf = true,
  showHeatmap = false,
  selectedLine = null,
  hot = null,
  onWordEnter,
  onWordLeave,
  onWordClick,
  onLineClick,
  className = 'overlay',
  focus = null,
  reviewed,
  matches,
  current,
}: Props) {
  if (
    !showOverlays ||
    !Number.isFinite(page.width) ||
    !Number.isFinite(page.height) ||
    page.width <= 0 ||
    page.height <= 0
  ) {
    return null;
  }

  const key = (line: number, word: number) => `${page.index}:${line}:${word}`;
  const renderWords = showWords || showHeatmap;
  const marked = page.lines.flatMap((line) =>
    line.words
      .map((w, i) => ({ line, w, i, k: key(line.id, i) }))
      .filter(({ w, i, k }) => isValidBox(w.box) && (matches?.has(k) || (focus?.line === line.id && focus.word === i))),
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
          const quad = isValidQuad(line.quad) ? line.quad : isValidBox(line.box) ? boxQuad(line.box) : null;
          if (!quad) return null;
          const selected = line.id === selectedLine;
          const points = quad.map((p) => `${p[0]},${p[1]}`).join(' ');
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
      {renderWords && (
        <g className="ov-words">
          {page.lines.map((line) =>
            line.words.map((w, i) => {
              if (!isValidBox(w.box)) return null;
              const [x0, y0, x1, y1] = w.box;
              const isHot = hot?.line === line.id && hot.word === i;
              const cls = [
                'ov-word',
                showHeatmap ? 'heat' : showConf ? confClass(w.conf) : 'plain',
                w.flagged && (showConf || showHeatmap) ? 'flag' : '',
                isHot ? 'hot' : '',
                reviewed?.has(key(line.id, i)) ? 'rev' : '',
              ]
                .filter(Boolean)
                .join(' ');
              return (
                <rect
                  key={`${line.id}-${i}`}
                  data-line={line.id}
                  data-word={i}
                  x={x0}
                  y={y0}
                  width={Math.max(1, x1 - x0)}
                  height={Math.max(1, y1 - y0)}
                  rx={Math.min(6, (y1 - y0) / 8)}
                  className={cls}
                  style={showHeatmap ? heatmapStyle(w) : undefined}
                  onPointerEnter={(e) => onWordEnter?.({ line: line.id, word: i }, e.currentTarget)}
                  onPointerLeave={() => onWordLeave?.()}
                  onClick={(e) => {
                    e.stopPropagation();
                    onWordClick?.({ line: line.id, word: i });
                    onLineClick?.(line.id);
                  }}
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
});

function boxQuad([x0, y0, x1, y1]: Box): number[][] {
  return [
    [x0, y0],
    [x1, y0],
    [x1, y1],
    [x0, y1],
  ];
}
