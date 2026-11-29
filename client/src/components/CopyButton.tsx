import { Check, Copy } from 'lucide-react';
import { useEffect, useState } from 'react';
import { copyText } from '../lib/format';

interface Props {
  text: string | (() => string);
  label?: string;
  copiedLabel?: string;
  className?: string;
}

export function CopyButton({ text, label = 'Copy', copiedLabel = 'Copied', className = 'btn' }: Props) {
  const [done, setDone] = useState(false);
  useEffect(() => {
    if (!done) return;
    const t = window.setTimeout(() => setDone(false), 1600);
    return () => window.clearTimeout(t);
  }, [done]);
  return (
    <button
      type="button"
      className={className}
      onClick={async () => setDone(await copyText(typeof text === 'function' ? text() : text))}
    >
      {done ? <Check aria-hidden /> : <Copy aria-hidden />}
      <span aria-live="polite">{done ? copiedLabel : label}</span>
    </button>
  );
}
