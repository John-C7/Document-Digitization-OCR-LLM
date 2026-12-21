// Pure immutable bounded undo/redo stack and per-word draft helpers for Studio editing.
import type { ReviewOp } from '../api/types';

export interface EditHistoryEntry {
  op: ReviewOp;
  inverse: ReviewOp;
  label: string;
  at: string;
}

export interface HistoryStack<T> {
  past: T[];
  future: T[];
  maxSize: number;
}

export function createHistory<T>(maxSize = 50): HistoryStack<T> {
  const limit = Number.isFinite(maxSize) ? Math.max(0, Math.floor(maxSize)) : 50;
  return { past: [], future: [], maxSize: limit };
}

export function pushHistory<T>(stack: HistoryStack<T>, item: T): HistoryStack<T> {
  if (stack.maxSize <= 0) {
    return { ...stack, past: [], future: [] };
  }
  const nextPast = [...stack.past, item];
  const past = nextPast.length > stack.maxSize ? nextPast.slice(nextPast.length - stack.maxSize) : nextPast;
  return {
    ...stack,
    past,
    future: [],
  };
}

export function undoHistory<T>(stack: HistoryStack<T>): { stack: HistoryStack<T>; item: T | null } {
  if (stack.past.length === 0) {
    return { stack, item: null };
  }
  const item = stack.past[stack.past.length - 1];
  const past = stack.past.slice(0, -1);
  const future = [item, ...stack.future];
  return {
    stack: { ...stack, past, future },
    item,
  };
}

export function redoHistory<T>(stack: HistoryStack<T>): { stack: HistoryStack<T>; item: T | null } {
  if (stack.future.length === 0) {
    return { stack, item: null };
  }
  const item = stack.future[0];
  const future = stack.future.slice(1);
  const past = [...stack.past, item];
  const trimmedPast = past.length > stack.maxSize ? past.slice(past.length - stack.maxSize) : past;
  return {
    stack: { ...stack, past: trimmedPast, future },
    item,
  };
}

export function canUndo<T>(stack: HistoryStack<T>): boolean {
  return stack.past.length > 0;
}

export function canRedo<T>(stack: HistoryStack<T>): boolean {
  return stack.future.length > 0;
}

export function setDraft(
  drafts: Record<string, string>,
  key: string,
  text: string,
  savedText: string,
): Record<string, string> {
  if (text === savedText) {
    if (!(key in drafts)) return drafts;
    const next = { ...drafts };
    delete next[key];
    return next;
  }
  if (drafts[key] === text) return drafts;
  return { ...drafts, [key]: text };
}

export function clearDraft(drafts: Record<string, string>, key: string): Record<string, string> {
  if (!(key in drafts)) return drafts;
  const next = { ...drafts };
  delete next[key];
  return next;
}

export function hasUnsavedDrafts(drafts: Record<string, string>): boolean {
  return Object.keys(drafts).length > 0;
}

export function dirtyCount(drafts: Record<string, string>): number {
  return Object.keys(drafts).length;
}
