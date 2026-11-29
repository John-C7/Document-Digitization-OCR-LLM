// The batch queue (spec 009): several files digitized one after another. Pure functions; the studio
// keeps the list in state and runs `nextWaiting` until there is none.

export type FileLike = Pick<File, 'name' | 'size' | 'lastModified' | 'type'>;
export type QueueState = 'waiting' | 'running' | 'done' | 'failed' | 'cancelled';

export interface QueueItem<F extends FileLike = File> {
  id: string;
  file: F;
  state: QueueState;
  runId?: string;
  error?: string;
}

export interface Limits {
  maxMb: number;
  maxPages: number;
}

const IMAGE_TYPES = ['image/png', 'image/jpeg', 'image/tiff', 'image/bmp', 'image/webp'];
const EXTENSIONS = /\.(png|jpe?g|tiff?|bmp|webp|pdf)$/i;

export const isPdf = (f: FileLike) => f.type === 'application/pdf' || /\.pdf$/i.test(f.name);

/** Why the backend would refuse this file, or null when it's fine. */
export function checkFile(f: FileLike, { maxMb, maxPages }: Limits): string | null {
  const image = IMAGE_TYPES.includes(f.type) || (!f.type && EXTENSIONS.test(f.name));
  if (!isPdf(f) && !image) {
    const what = f.name.includes('.') ? `a .${f.name.split('.').pop()} file` : 'not an image';
    return `That's ${what}. Use an image (PNG, JPEG, TIFF, BMP or WebP) or a PDF of up to ${maxPages} pages.`;
  }
  if (f.size > maxMb * 1024 * 1024) return `It is ${(f.size / 1024 / 1024).toFixed(1)} MB. The limit is ${maxMb} MB.`;
  return null;
}

const same = (a: FileLike, b: FileLike) => a.name === b.name && a.size === b.size && a.lastModified === b.lastModified;

let seq = 0;

/** Add files to the end of the queue. Files already queued and files the backend would refuse are
 *  left out, each with the reason. */
export function enqueue<F extends FileLike>(
  items: QueueItem<F>[],
  files: F[],
  limits: Limits,
): { items: QueueItem<F>[]; rejected: { name: string; reason: string }[] } {
  const next = [...items];
  const rejected: { name: string; reason: string }[] = [];
  for (const file of files) {
    const why = checkFile(file, limits);
    if (why) rejected.push({ name: file.name, reason: why });
    else if (next.some((x) => same(x.file, file) && x.state !== 'cancelled' && x.state !== 'failed'))
      rejected.push({ name: file.name, reason: 'It is already in the queue.' });
    else next.push({ id: `q${++seq}`, file, state: 'waiting' });
  }
  return { items: next, rejected };
}

export const nextWaiting = <F extends FileLike>(items: QueueItem<F>[]) => items.find((x) => x.state === 'waiting');

/** Record what happened to one item (or put it back to waiting). */
export function settle<F extends FileLike>(
  items: QueueItem<F>[],
  id: string,
  patch: { state: QueueState; runId?: string; error?: string },
): QueueItem<F>[] {
  return items.map((x) => (x.id === id ? { ...x, state: patch.state, runId: patch.runId, error: patch.error } : x));
}

export function summary(items: QueueItem<FileLike>[]) {
  const count = (s: QueueState) => items.filter((x) => x.state === s).length;
  return {
    total: items.length,
    waiting: count('waiting'),
    running: count('running'),
    done: count('done'),
    failed: count('failed'),
    cancelled: count('cancelled'),
  };
}
