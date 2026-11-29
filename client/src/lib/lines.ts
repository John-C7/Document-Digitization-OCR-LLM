/** The item with the lowest confidence (the line the Engines tab opens on). */
export function lowest<T extends { conf: number }>(items: T[]): T | undefined {
  return items.reduce<T | undefined>((m, l) => (!m || l.conf < m.conf ? l : m), undefined);
}
