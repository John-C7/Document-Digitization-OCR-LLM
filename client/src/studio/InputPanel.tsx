import { Camera, FileUp, X } from 'lucide-react';
import { useRef, useState, type DragEvent, type ReactNode } from 'react';
import type { Health, Sample } from '../api/types';
import { bytes } from '../lib/format';
import { CameraDialog } from './CameraDialog';

export type Input = { kind: 'sample'; id: string } | { kind: 'file'; file: File; url: string | null };

interface Props {
  samples: Sample[];
  input: Input | null;
  limits: Health['limits'] | null;
  onSample: (id: string) => void;
  /** One or more files (spec 009). Returns the ones left out, each with the reason. */
  onFiles: (files: File[]) => { name: string; reason: string }[];
  onClear: () => void;
  /** The batch queue, shown under the drop zone when there is one. */
  queue?: ReactNode;
  disabled?: boolean;
}

export function InputPanel({ samples, input, limits, onSample, onFiles, onClear, queue, disabled }: Props) {
  const fileInput = useRef<HTMLInputElement>(null);
  const [drag, setDrag] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [camera, setCamera] = useState(false);
  const maxMb = limits?.max_upload_mb ?? 25;
  const maxPages = limits?.max_pdf_pages ?? 10;

  const accept = (list: FileList | File[] | null | undefined) => {
    const files = Array.from(list ?? []);
    if (!files.length) return;
    const left = onFiles(files);
    if (!left.length) setError(null);
    else if (files.length === 1) setError(left[0].reason);
    else setError(`${left.length === files.length ? 'No file was' : `${left.length} of ${files.length} files were not`} added. ${left.map((r) => `${r.name}: ${r.reason}`).join(' ')}`);
  };

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDrag(false);
    if (!disabled) accept(e.dataTransfer.files);
  };

  return (
    <section className="panel-section" aria-labelledby="h-input">
      <h2 id="h-input" className="panel-title">
        Document
      </h2>
      <div className="sample-picker" role="radiogroup" aria-label="Bundled samples">
        {samples.map((s) => {
          const on = input?.kind === 'sample' && input.id === s.id;
          return (
            <button
              key={s.id}
              type="button"
              role="radio"
              aria-checked={on}
              className={`sample-opt${on ? ' on' : ''}`}
              onClick={() => onSample(s.id)}
              disabled={disabled}
              title={s.description}
            >
              <span className="sample-opt-img">
                <img src={s.image_url} alt="" loading="lazy" />
              </span>
              <span className="sample-opt-title">{s.title}</span>
            </button>
          );
        })}
      </div>

      <div
        className={`dropzone${drag ? ' drag' : ''}`}
        onDragOver={(e) => {
          e.preventDefault();
          if (!disabled) setDrag(true);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={onDrop}
      >
        <FileUp aria-hidden />
        <p>
          Drop images or PDFs, or{' '}
          <button type="button" className="linklike" onClick={() => fileInput.current?.click()} disabled={disabled}>
            browse
          </button>
        </p>
        <p className="hint">
          Up to {maxMb} MB each. PDFs: the first {maxPages} pages are read. Several files are read one after another.
        </p>
        <input
          ref={fileInput}
          type="file"
          className="visually-hidden"
          tabIndex={-1}
          aria-hidden
          multiple
          accept="image/png,image/jpeg,image/tiff,image/bmp,image/webp,application/pdf,.pdf,.tif,.tiff"
          onChange={(e) => {
            accept(e.target.files);
            e.target.value = '';
          }}
        />
      </div>

      <button type="button" className="btn btn-block" onClick={() => setCamera(true)} disabled={disabled}>
        <Camera aria-hidden /> Use camera
      </button>

      {error && (
        <p className="notice error" role="alert">
          {error}
        </p>
      )}

      {queue}

      {!queue && input?.kind === 'file' && (
        <div className="current-file">
          <span className="current-file-name" title={input.file.name}>
            {input.file.name}
          </span>
          <span className="hint num">{bytes(input.file.size)}</span>
          <button type="button" className="icon-btn" onClick={onClear} aria-label="Remove file" disabled={disabled}>
            <X aria-hidden />
          </button>
        </div>
      )}

      <CameraDialog open={camera} onClose={() => setCamera(false)} onCapture={(f) => accept([f])} />
    </section>
  );
}
