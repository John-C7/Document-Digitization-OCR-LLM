// A small run for the lib tests: two pages, the consensus words with each engine's vote.
import type { Run, Word } from '../api/types';

type W = [text: string, conf: number, votes?: Record<string, string | null>];

const word = ([text, conf, votes]: W): Word => ({
  text,
  conf,
  votes: votes ?? { paddle: text, crnn: text.toUpperCase(), tesseract: text },
  support: ['paddle'],
  box: null,
  flagged: conf < 0.6,
});

export function makeRun(pages: W[][][]): Run {
  return {
    id: 'abcdef012345',
    version: 'test',
    created_at: '2026-10-03T12:00:00',
    source: { name: 'test', kind: 'upload', sample_id: null, pages: pages.length },
    options: { preprocess: { deskew: true, normalize_illumination: true, binarization: 'sauvola' }, engines: [], weights: {} },
    engines_used: ['paddle', 'crnn', 'tesseract'],
    pages: pages.map((lines, index) => ({
      index,
      width: 100,
      height: 100,
      skew_deg: 0,
      detector: 'test',
      timings_ms: {},
      images: { original: '', deskewed: '', normalized: '', enhanced: '', binary: '' },
      lines: lines.map((ws, id) => ({
        id: id * 10,
        box: [0, 0, 100, 10],
        quad: [],
        text: ws.map((w) => w[0]).join(' '),
        conf: 0.9,
        hypotheses: {},
        words: ws.map(word),
      })),
    })),
    summary: { lines: 0, words: 0, flagged: pages.flat(2).filter((w) => w[1] < 0.6).length, mean_conf: 0.8, seconds: 1 },
    text: '',
    correction: null,
    review: null,
    final: Object.fromEntries(pages.map((lines, i) => [String(i), lines.map((ws) => ws.map((w) => w[0]))])),
    ground_truth: null,
    metrics: null,
  };
}
