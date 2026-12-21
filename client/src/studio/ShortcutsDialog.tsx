import { X } from 'lucide-react';
import { useEffect, useRef } from 'react';

const GROUPS: { title: string; keys: [string, string][] }[] = [
  {
    title: 'Anywhere in the studio',
    keys: [
      ['/', 'find in this document'],
      ['Ctrl/⌘ Shift F', 'find in this document'],
      ['Ctrl/⌘ Z', 'undo last edit'],
      ['Ctrl/⌘ Shift Z', 'redo last edit'],
      ['Ctrl/⌘ Y', 'redo last edit'],
      ['?', 'this list'],
    ],
  },
  {
    title: 'Find bar',
    keys: [
      ['Enter', 'next match'],
      ['Shift Enter', 'previous match'],
      ['Esc', 'close'],
    ],
  },
  {
    title: 'Review tab',
    keys: [
      ['Enter', 'confirm the word'],
      ['1–5', 'pick a reading'],
      ['E', 'type the word'],
      ['⌫ / Delete', 'remove the word'],
      ['J / →', 'next word'],
      ['K / ←', 'previous word'],
      ['U', 'undo the decision'],
    ],
  },
  {
    title: 'Page viewer (when focused)',
    keys: [
      ['Arrows', 'pan'],
      ['+ / −', 'zoom'],
      ['0', 'fit'],
      ['W', 'fit width'],
      ['1', 'actual size'],
      ['F', 'fullscreen'],
    ],
  },
];

export function ShortcutsDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const d = dialog.current;
    if (!d) return;
    if (open && !d.open) d.showModal();
    if (!open && d.open) d.close();
  }, [open]);
  return (
    <dialog
      ref={dialog}
      className="dialog shortcuts"
      aria-labelledby="shortcuts-title"
      onClose={onClose}
      onClick={(e) => {
        if (e.target === dialog.current) onClose();
      }}
    >
      <div className="dialog-head">
        <h2 id="shortcuts-title">Keyboard shortcuts</h2>
        <button type="button" className="icon-btn" onClick={onClose} aria-label="Close">
          <X aria-hidden />
        </button>
      </div>
      <div className="shortcut-groups">
        {GROUPS.map((g) => (
          <section key={g.title}>
            <h3 className="field-label">{g.title}</h3>
            <dl>
              {g.keys.map(([k, what]) => (
                <div key={k + what}>
                  <dt>
                    <kbd>{k}</kbd>
                  </dt>
                  <dd>{what}</dd>
                </div>
              ))}
            </dl>
          </section>
        ))}
      </div>
    </dialog>
  );
}
