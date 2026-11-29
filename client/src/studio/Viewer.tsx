import { Maximize, Minus, Plus } from 'lucide-react';
import { useCallback, useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react';
import type { Page, Stage } from '../api/types';
import { PageOverlay, type WordRef } from '../components/PageOverlay';
import { WordPopover, type Anchor } from '../components/WordPopover';

const STAGES: { key: Stage; label: string }[] = [
  { key: 'original', label: 'Original' },
  { key: 'deskewed', label: 'Deskewed' },
  { key: 'normalized', label: 'Normalised' },
  { key: 'enhanced', label: 'Enhanced' },
  { key: 'binary', label: 'Binary' },
];

export interface Overlays {
  lines: boolean;
  words: boolean;
  conf: boolean;
}

interface Props {
  /** A digitized page, or a bare preview (no lines) before the first run. */
  page: Page | null;
  previewSrc?: string | null;
  previewLabel?: string;
  pageCount: number;
  pageIndex: number;
  onPage: (i: number) => void;
  stage: Stage;
  onStage: (s: Stage) => void;
  overlays: Overlays;
  onOverlays: (o: Overlays) => void;
  selectedLine: number | null;
  onSelectLine: (id: number) => void;
  hot: WordRef | null;
  hotFromViewer: boolean;
  onHot: (ref: WordRef | null) => void;
  engines: string[];
  labels: (e: string) => string;
  /** Bumped when another panel selects a line, so the viewer brings it into view. */
  revealToken: number;
  /** The word being proofread or the current find match; bumping focusToken brings it into view. */
  focus?: WordRef | null;
  focusToken?: number;
  reviewed?: Set<string>;
  matches?: Set<string>;
  current?: Set<string>;
  children?: React.ReactNode;
}

interface View {
  s: number;
  x: number;
  y: number;
}

const MIN = 0.05;
const MAX = 8;

export function Viewer(props: Props) {
  const { page, previewSrc, pageCount, pageIndex, onPage, stage, onStage, overlays, onOverlays } = props;
  const viewport = useRef<HTMLDivElement>(null);
  const [view, setView] = useState<View>({ s: 1, x: 0, y: 0 });
  const [natural, setNatural] = useState<{ src: string; w: number; h: number } | null>(null);
  const [anchor, setAnchor] = useState<Anchor | null>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const drag = useRef<{ id: number; x: number; y: number; vx: number; vy: number; moved: boolean } | null>(null);
  const pointers = useRef(new Map<number, { x: number; y: number }>());
  const pinch = useRef<{ d: number; s: number } | null>(null);
  const suppressClick = useRef(false);

  const src = page ? page.images[stage] ?? page.images.original : previewSrc ?? null;
  const nat = natural && natural.src === src ? natural : null;
  const width = page?.width ?? nat?.w ?? 0;
  const height = page?.height ?? nat?.h ?? 0;

  // track the viewport size
  useLayoutEffect(() => {
    const el = viewport.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setSize({ w: e.contentRect.width, h: e.contentRect.height }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const fit = useCallback(() => {
    if (!width || !height || !size.w || !size.h) return;
    const pad = 16;
    const s = Math.min((size.w - pad * 2) / width, (size.h - pad * 2) / height, 4);
    setView({ s, x: (size.w - width * s) / 2, y: Math.max(pad, (size.h - height * s) / 2) });
  }, [width, height, size.w, size.h]);

  // fit when the document, the page or the viewport changes; a stage switch keeps the zoom
  const docKey = page ? page.images.original : previewSrc ?? '';
  const sizeKey = `${Math.round(size.w)}x${Math.round(size.h)}|${width}x${height}`;
  const fitted = useRef('');
  useLayoutEffect(() => {
    const key = `${docKey}|${sizeKey}`;
    if (fitted.current === key) return;
    fitted.current = key;
    fit();
  }, [docKey, sizeKey, fit]);

  const zoomAt = useCallback((factor: number, px?: number, py?: number) => {
    setView((v) => {
      const s = Math.min(MAX, Math.max(MIN, v.s * factor));
      const cx = px ?? (viewport.current?.clientWidth ?? 0) / 2;
      const cy = py ?? (viewport.current?.clientHeight ?? 0) / 2;
      const k = s / v.s;
      return { s, x: cx - (cx - v.x) * k, y: cy - (cy - v.y) * k };
    });
  }, []);

  const actual = () => {
    const cx = size.w / 2;
    const cy = size.h / 2;
    setView((v) => ({ s: 1, x: cx - (cx - v.x) / v.s, y: cy - (cy - v.y) / v.s }));
  };

  // wheel / trackpad pinch zoom around the cursor (needs a non-passive listener)
  useEffect(() => {
    const el = viewport.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const r = el.getBoundingClientRect();
      const dy = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
      zoomAt(Math.exp(-dy * (e.ctrlKey ? 0.01 : 0.0015)), e.clientX - r.left, e.clientY - r.top);
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [zoomAt]);

  // bring a line selected elsewhere (or the focused word) into view
  const { revealToken, selectedLine, focus, focusToken } = props;
  const reveal = useCallback((box: [number, number, number, number]) => {
    const el = viewport.current;
    if (!el) return;
    setView((v) => {
      const [x0, y0, x1, y1] = box;
      const left = v.x + x0 * v.s;
      const right = v.x + x1 * v.s;
      const top = v.y + y0 * v.s;
      const bottom = v.y + y1 * v.s;
      const W = el.clientWidth;
      const H = el.clientHeight;
      if (left >= 0 && right <= W && top >= 0 && bottom <= H) return v;
      let { x, y } = v;
      if (top < 0 || bottom > H) y = H / 2 - ((y0 + y1) / 2) * v.s;
      if (left < 0 || right > W) x = right - left > W ? 16 - x0 * v.s : W / 2 - ((x0 + x1) / 2) * v.s;
      return { ...v, x, y };
    });
  }, []);
  useEffect(() => {
    if (!revealToken || !page || selectedLine == null) return;
    const line = page.lines.find((l) => l.id === selectedLine);
    if (line) reveal(line.box);
  }, [revealToken, page, selectedLine, reveal]);
  useEffect(() => {
    if (!focusToken || !page || !focus) return;
    const line = page.lines.find((l) => l.id === focus.line);
    const box = line?.words[focus.word]?.box ?? line?.box;
    if (box) reveal(box);
  }, [focusToken, page, focus, reveal]);

  const local = (e: { clientX: number; clientY: number }) => {
    const r = viewport.current!.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };

  const onPointerDown = (e: PointerEvent<HTMLDivElement>) => {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    const p = local(e);
    pointers.current.set(e.pointerId, p);
    if (pointers.current.size === 2) {
      const [a, b] = [...pointers.current.values()];
      pinch.current = { d: Math.hypot(a.x - b.x, a.y - b.y), s: view.s };
      drag.current = null;
      return;
    }
    drag.current = { id: e.pointerId, x: p.x, y: p.y, vx: view.x, vy: view.y, moved: false };
  };

  const onPointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (!pointers.current.has(e.pointerId)) return;
    const p = local(e);
    pointers.current.set(e.pointerId, p);
    if (pinch.current && pointers.current.size === 2) {
      const [a, b] = [...pointers.current.values()];
      const d = Math.hypot(a.x - b.x, a.y - b.y);
      const target = Math.min(MAX, Math.max(MIN, pinch.current.s * (d / pinch.current.d)));
      zoomAt(target / view.s, (a.x + b.x) / 2, (a.y + b.y) / 2);
      suppressClick.current = true;
      return;
    }
    const g = drag.current;
    if (!g || g.id !== e.pointerId) return;
    const dx = p.x - g.x;
    const dy = p.y - g.y;
    if (!g.moved && Math.hypot(dx, dy) > 4) {
      g.moved = true;
      viewport.current?.setPointerCapture(e.pointerId);
      setAnchor(null);
      props.onHot(null);
    }
    if (g.moved) setView((v) => ({ ...v, x: g.vx + dx, y: g.vy + dy }));
  };

  const endPointer = (e: PointerEvent<HTMLDivElement>) => {
    pointers.current.delete(e.pointerId);
    if (pointers.current.size < 2) pinch.current = null;
    if (drag.current?.id === e.pointerId) {
      if (drag.current.moved) suppressClick.current = true;
      drag.current = null;
    }
  };

  const onKey = (e: KeyboardEvent<HTMLDivElement>) => {
    const step = 48;
    const keys: Record<string, () => void> = {
      ArrowLeft: () => setView((v) => ({ ...v, x: v.x + step })),
      ArrowRight: () => setView((v) => ({ ...v, x: v.x - step })),
      ArrowUp: () => setView((v) => ({ ...v, y: v.y + step })),
      ArrowDown: () => setView((v) => ({ ...v, y: v.y - step })),
      '+': () => zoomAt(1.25),
      '=': () => zoomAt(1.25),
      '-': () => zoomAt(0.8),
      '0': fit,
      '1': actual,
    };
    const fn = keys[e.key];
    if (fn) {
      e.preventDefault();
      fn();
    }
  };

  const enterWord = (ref: WordRef, el: SVGRectElement) => {
    if (drag.current?.moved) return;
    const vr = viewport.current!.getBoundingClientRect();
    const r = el.getBoundingClientRect();
    setAnchor({ x: r.left - vr.left, y: r.top - vr.top, w: r.width, h: r.height });
    props.onHot(ref);
  };

  const hotWord =
    props.hot && page ? page.lines.find((l) => l.id === props.hot!.line)?.words[props.hot.word] ?? null : null;
  const showPopover = props.hotFromViewer && anchor && hotWord;

  return (
    <div className="viewer">
      <div className="viewer-bar" role="toolbar" aria-label="Viewer">
        <div className="seg stage-seg" role="radiogroup" aria-label="Image stage">
          {STAGES.map((s) => (
            <button
              key={s.key}
              type="button"
              role="radio"
              aria-checked={stage === s.key}
              onClick={() => onStage(s.key)}
              disabled={!page}
            >
              {s.label}
            </button>
          ))}
        </div>
        <div className="seg" role="group" aria-label="Overlays">
          {(
            [
              ['lines', 'Lines'],
              ['words', 'Words'],
              ['conf', 'Confidence'],
            ] as const
          ).map(([k, label]) => (
            <button
              key={k}
              type="button"
              aria-pressed={overlays[k]}
              onClick={() => onOverlays({ ...overlays, [k]: !overlays[k] })}
              disabled={!page}
            >
              {label}
            </button>
          ))}
        </div>
        <div className="zoom-group" role="group" aria-label="Zoom">
          <button type="button" className="icon-btn" onClick={() => zoomAt(0.8)} aria-label="Zoom out" disabled={!src}>
            <Minus aria-hidden />
          </button>
          <span className="zoom-value num" aria-live="polite" aria-label={`Zoom ${Math.round(view.s * 100)} percent`}>
            {Math.round(view.s * 100)}%
          </span>
          <button type="button" className="icon-btn" onClick={() => zoomAt(1.25)} aria-label="Zoom in" disabled={!src}>
            <Plus aria-hidden />
          </button>
          <button type="button" className="btn btn-quiet btn-small" onClick={fit} disabled={!src} title="Fit (0)">
            <Maximize aria-hidden /> Fit
          </button>
          <button type="button" className="btn btn-quiet btn-small" onClick={actual} disabled={!src} title="Actual size (1)">
            100%
          </button>
        </div>
        {pageCount > 1 && (
          <label className="page-picker">
            <span className="field-label">Page</span>
            <select value={pageIndex} onChange={(e) => onPage(Number(e.target.value))}>
              {Array.from({ length: pageCount }, (_, i) => (
                <option key={i} value={i}>
                  {i + 1} of {pageCount}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>

      <div
        ref={viewport}
        className="viewport"
        tabIndex={src ? 0 : -1}
        role="region"
        aria-label={`Document${props.previewLabel ? `: ${props.previewLabel}` : ''}. Arrow keys pan, plus and minus zoom, 0 fits.`}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={endPointer}
        onPointerCancel={endPointer}
        onPointerLeave={() => {
          if (!drag.current) {
            setAnchor(null);
            if (props.hotFromViewer) props.onHot(null);
          }
        }}
        onClickCapture={(e) => {
          if (suppressClick.current) {
            e.stopPropagation();
            suppressClick.current = false;
          }
        }}
        onKeyDown={onKey}
      >
        {src && width > 0 && (
          <div
            className="canvas"
            style={{ width, height, transform: `translate(${view.x}px, ${view.y}px) scale(${view.s})` }}
          >
            <img src={src} width={width} height={height} alt="" draggable={false} />
            {page && (
              <PageOverlay
                page={page}
                showLines={overlays.lines}
                showWords={overlays.words}
                showConf={overlays.conf}
                selectedLine={props.selectedLine}
                hot={props.hot}
                onWordEnter={enterWord}
                onWordLeave={() => {
                  setAnchor(null);
                  props.onHot(null);
                }}
                onLineClick={props.onSelectLine}
                focus={props.focus}
                reviewed={props.reviewed}
                matches={props.matches}
                current={props.current}
              />
            )}
          </div>
        )}
        {src && !width && (
          // measure the preview's natural size before drawing it
          <img
            src={src}
            alt=""
            className="measure"
            onLoad={(e) => setNatural({ src, w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })}
          />
        )}
        {showPopover && (
          <WordPopover
            word={hotWord}
            anchor={anchor}
            engines={props.engines}
            labels={props.labels}
          />
        )}
        {props.children}
      </div>
    </div>
  );
}
