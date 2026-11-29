import { describe, expect, it } from 'vitest';
import { checkFile, enqueue, nextWaiting, settle, summary, type FileLike } from './queue';

const SCENARIO = 'SC-009-04';
const limits = { maxMb: 25, maxPages: 10 };
const f = (name: string, size = 1000, type = 'image/jpeg', lastModified = 1): FileLike => ({ name, size, type, lastModified });

describe(`batch queue (${SCENARIO})`, () => {
  it('queues new files in order and says why others were left out', () => {
    const a = f('page-1.jpg');
    const { items, rejected } = enqueue([], [a, f('notes.docx', 10, 'application/msword'), f('scan.pdf', 26 * 1024 * 1024, 'application/pdf'), a], limits);
    expect(items.map((x) => [x.file.name, x.state])).toEqual([['page-1.jpg', 'waiting']]);
    expect(rejected.map((r) => r.name)).toEqual(['notes.docx', 'scan.pdf', 'page-1.jpg']);
    expect(rejected[0].reason).toMatch(/\.docx file/);
    expect(rejected[1].reason).toMatch(/limit is 25 MB/);
    expect(rejected[2].reason).toMatch(/already in the queue/);
    expect(checkFile(f('IMG_1.HEIC', 10, ''), limits)).toMatch(/\.HEIC file/);
    expect(checkFile(f('page.tif', 10, ''), limits)).toBeNull();
  });

  it('runs waiting items in order, records how each ended, and counts them', () => {
    let { items } = enqueue([], [f('1.png'), f('2.png'), f('3.png')], limits);
    const first = nextWaiting(items)!;
    expect(first.file.name).toBe('1.png');
    items = settle(items, first.id, { state: 'done', runId: 'aaaaaaaaaaaa' });
    items = settle(items, nextWaiting(items)!.id, { state: 'failed', error: 'No text' });
    expect(nextWaiting(items)!.file.name).toBe('3.png');
    expect(items[0]).toMatchObject({ state: 'done', runId: 'aaaaaaaaaaaa' });
    expect(summary(items)).toEqual({ total: 3, waiting: 1, running: 0, done: 1, failed: 1, cancelled: 0 });
    // a failed file can be queued again
    expect(enqueue(items, [f('2.png')], limits).items).toHaveLength(4);
  });
});
