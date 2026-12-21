import { describe, expect, it } from 'vitest';
import {
  canRedo,
  canUndo,
  clearDraft,
  createHistory,
  dirtyCount,
  hasUnsavedDrafts,
  pushHistory,
  redoHistory,
  setDraft,
  undoHistory,
  type EditHistoryEntry,
} from './history';

function makeEntry(label: string, text: string, prevText = ''): EditHistoryEntry {
  return {
    op: { page: 0, line: 1, word: 0, action: 'edit', text },
    inverse: prevText
      ? { page: 0, line: 1, word: 0, action: 'edit', text: prevText }
      : { page: 0, line: 1, word: 0, action: 'clear' },
    label,
    at: '2026-01-01T00:00:00.000Z',
  };
}

describe('bounded undo/redo history stack', () => {
  it('starts empty with default maxSize 50', () => {
    const h = createHistory<EditHistoryEntry>();
    expect(h.past).toEqual([]);
    expect(h.future).toEqual([]);
    expect(h.maxSize).toBe(50);
    expect(canUndo(h)).toBe(false);
    expect(canRedo(h)).toBe(false);
  });

  it('pushes entries immutably and enables undo', () => {
    const h0 = createHistory<string>(10);
    const h1 = pushHistory(h0, 'a');
    const h2 = pushHistory(h1, 'b');

    expect(h0.past).toEqual([]);
    expect(h1.past).toEqual(['a']);
    expect(h2.past).toEqual(['a', 'b']);
    expect(canUndo(h2)).toBe(true);
    expect(canRedo(h2)).toBe(false);
  });

  it('trims oldest past entries when exceeding maxSize', () => {
    let h = createHistory<number>(3);
    h = pushHistory(h, 1);
    h = pushHistory(h, 2);
    h = pushHistory(h, 3);
    h = pushHistory(h, 4);
    h = pushHistory(h, 5);

    expect(h.past).toEqual([3, 4, 5]);
    expect(h.past).toHaveLength(3);
  });

  it('handles maxSize 0 and negative values safely', () => {
    const h0 = createHistory<string>(-5);
    expect(h0.maxSize).toBe(0);
    const h1 = pushHistory(h0, 'ignored');
    expect(h1.past).toEqual([]);
    expect(canUndo(h1)).toBe(false);
  });

  it('undoes and redoes in LIFO order without mutating prior snapshots', () => {
    const e1 = makeEntry('edit 1', 'alpha');
    const e2 = makeEntry('edit 2', 'beta', 'alpha');
    const e3 = makeEntry('edit 3', 'gamma', 'beta');

    let h = createHistory<EditHistoryEntry>(10);
    h = pushHistory(h, e1);
    h = pushHistory(h, e2);
    h = pushHistory(h, e3);
    const snapshot = h;

    const u1 = undoHistory(h);
    expect(u1.item).toBe(e3);
    expect(u1.stack.past).toEqual([e1, e2]);
    expect(u1.stack.future).toEqual([e3]);
    expect(canRedo(u1.stack)).toBe(true);

    const u2 = undoHistory(u1.stack);
    expect(u2.item).toBe(e2);
    expect(u2.stack.past).toEqual([e1]);
    expect(u2.stack.future).toEqual([e2, e3]);

    const r1 = redoHistory(u2.stack);
    expect(r1.item).toBe(e2);
    expect(r1.stack.past).toEqual([e1, e2]);
    expect(r1.stack.future).toEqual([e3]);

    const r2 = redoHistory(r1.stack);
    expect(r2.item).toBe(e3);
    expect(r2.stack.past).toEqual([e1, e2, e3]);
    expect(r2.stack.future).toEqual([]);
    expect(canRedo(r2.stack)).toBe(false);

    // Original snapshot untouched
    expect(snapshot.past).toEqual([e1, e2, e3]);
    expect(snapshot.future).toEqual([]);
  });

  it('clears future branch when pushing after an undo', () => {
    let h = createHistory<string>(10);
    h = pushHistory(h, 'one');
    h = pushHistory(h, 'two');
    h = pushHistory(h, 'three');

    const undone = undoHistory(undoHistory(h).stack).stack;
    expect(undone.past).toEqual(['one']);
    expect(undone.future).toEqual(['two', 'three']);

    const branched = pushHistory(undone, 'replacement');
    expect(branched.past).toEqual(['one', 'replacement']);
    expect(branched.future).toEqual([]);
    expect(canRedo(branched)).toBe(false);
  });

  it('returns null item and same stack when undoing or redoing empty stacks', () => {
    const empty = createHistory<string>(5);
    const u = undoHistory(empty);
    expect(u.item).toBeNull();
    expect(u.stack).toBe(empty);

    const r = redoHistory(empty);
    expect(r.item).toBeNull();
    expect(r.stack).toBe(empty);
  });
});

describe('draft map helpers', () => {
  it('sets, updates, and deletes drafts when matching saved text', () => {
    const d0: Record<string, string> = {};
    expect(hasUnsavedDrafts(d0)).toBe(false);
    expect(dirtyCount(d0)).toBe(0);

    // Setting equal to saved text on missing key is a no-op
    expect(setDraft(d0, '0:1:0', 'hello', 'hello')).toBe(d0);

    const d1 = setDraft(d0, '0:1:0', 'helo', 'hello');
    expect(d1).toEqual({ '0:1:0': 'helo' });
    expect(d0).toEqual({});
    expect(hasUnsavedDrafts(d1)).toBe(true);
    expect(dirtyCount(d1)).toBe(1);

    // Setting identical draft value returns same reference
    expect(setDraft(d1, '0:1:0', 'helo', 'hello')).toBe(d1);

    const d2 = setDraft(d1, '0:2:3', 'world', 'word');
    expect(dirtyCount(d2)).toBe(2);

    // Reverting to saved text deletes only that key
    const d3 = setDraft(d2, '0:1:0', 'hello', 'hello');
    expect(d3).toEqual({ '0:2:3': 'world' });
    expect(dirtyCount(d3)).toBe(1);
    expect(hasUnsavedDrafts(d3)).toBe(true);
  });

  it('clears individual drafts without mutating existing map', () => {
    const d = { '0:1:0': 'foo', '0:1:1': 'bar' };
    expect(clearDraft(d, '9:9:9')).toBe(d);

    const cleared = clearDraft(d, '0:1:0');
    expect(cleared).toEqual({ '0:1:1': 'bar' });
    expect(d).toEqual({ '0:1:0': 'foo', '0:1:1': 'bar' });

    const empty = clearDraft(cleared, '0:1:1');
    expect(empty).toEqual({});
    expect(hasUnsavedDrafts(empty)).toBe(false);
    expect(dirtyCount(empty)).toBe(0);
  });
});
