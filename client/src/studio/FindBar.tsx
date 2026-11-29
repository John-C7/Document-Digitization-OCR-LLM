import { ChevronDown, ChevronUp, Search, X } from 'lucide-react';
import { useEffect, useRef } from 'react';
import { MIN_QUERY } from '../lib/find';

interface Props {
  query: string;
  onQuery: (q: string) => void;
  count: number;
  index: number; // current match, -1 when none
  onStep: (dir: 1 | -1) => void;
  onClose: () => void;
  /** Bumped to focus the field again when the shortcut is pressed while it is open. */
  focusToken: number;
}

/** Find in this run (spec 010): "3 of 11", Enter / Shift+Enter to step, Escape to close. */
export function FindBar({ query, onQuery, count, index, onStep, onClose, focusToken }: Props) {
  const field = useRef<HTMLInputElement>(null);
  useEffect(() => {
    field.current?.focus();
    field.current?.select();
  }, [focusToken]);

  const short = query.trim().length > 0 && query.trim().length < MIN_QUERY;
  return (
    <div className="find-bar" role="search">
      <Search aria-hidden className="find-icon" />
      <label htmlFor="find-input" className="visually-hidden">
        Find in this document
      </label>
      <input
        ref={field}
        id="find-input"
        type="search"
        value={query}
        placeholder="Find in this document"
        spellCheck={false}
        autoComplete="off"
        onChange={(e) => onQuery(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter') {
            e.preventDefault();
            onStep(e.shiftKey ? -1 : 1);
          } else if (e.key === 'Escape') {
            e.preventDefault();
            onClose();
          }
        }}
      />
      <span className="find-count num" aria-live="polite">
        {short
          ? 'type more'
          : !query.trim()
            ? ''
            : !count
              ? 'no matches'
              : index < 0
                ? `${count} ${count === 1 ? 'match' : 'matches'}`
                : `${index + 1} of ${count}`}
      </span>
      <button type="button" className="icon-btn" onClick={() => onStep(-1)} disabled={!count} aria-label="Previous match (Shift+Enter)">
        <ChevronUp aria-hidden />
      </button>
      <button type="button" className="icon-btn" onClick={() => onStep(1)} disabled={!count} aria-label="Next match (Enter)">
        <ChevronDown aria-hidden />
      </button>
      <button type="button" className="icon-btn" onClick={onClose} aria-label="Close find (Escape)">
        <X aria-hidden />
      </button>
    </div>
  );
}
