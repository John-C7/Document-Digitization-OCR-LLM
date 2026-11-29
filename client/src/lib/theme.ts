// Theme: follows prefers-color-scheme until the reader picks one; the pick is stored in
// localStorage and applied as data-theme on <html> (index.html applies it before first paint).
import { useCallback, useSyncExternalStore } from 'react';

export type Theme = 'light' | 'dark';
const KEY = 'dd-theme';
const listeners = new Set<() => void>();

function stored(): Theme | null {
  try {
    const t = localStorage.getItem(KEY);
    return t === 'light' || t === 'dark' ? t : null;
  } catch {
    return null;
  }
}

const media = () => window.matchMedia('(prefers-color-scheme: dark)');

function current(): Theme {
  return stored() ?? (media().matches ? 'dark' : 'light');
}

function subscribe(cb: () => void) {
  listeners.add(cb);
  const m = media();
  m.addEventListener('change', cb);
  return () => {
    listeners.delete(cb);
    m.removeEventListener('change', cb);
  };
}

export function setTheme(t: Theme) {
  try {
    localStorage.setItem(KEY, t);
  } catch {
    // private mode: the choice lasts for this page only
  }
  document.documentElement.dataset.theme = t;
  listeners.forEach((l) => l());
}

export function useTheme(): [Theme, () => void] {
  const theme = useSyncExternalStore(subscribe, current, () => 'light' as Theme);
  const toggle = useCallback(() => setTheme(current() === 'dark' ? 'light' : 'dark'), []);
  return [theme, toggle];
}
