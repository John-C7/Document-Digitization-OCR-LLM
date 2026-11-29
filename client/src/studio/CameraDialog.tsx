import { Camera, X } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';

interface Props {
  open: boolean;
  onClose: () => void;
  onCapture: (file: File) => void;
}

function cameraError(ex: unknown): string {
  const name = ex instanceof DOMException ? ex.name : '';
  if (name === 'NotAllowedError') return 'Camera access was blocked. Allow it in the browser’s site settings and try again.';
  if (name === 'NotFoundError' || name === 'OverconstrainedError') return 'No camera was found on this device.';
  if (name === 'NotReadableError') return 'The camera is in use by another application.';
  return `The camera couldn't start${ex instanceof Error && ex.message ? `: ${ex.message}` : '.'}`;
}

/** getUserMedia capture. The photo goes through the same upload path as a dropped file. */
export function CameraDialog({ open, onClose, onCapture }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const video = useRef<HTMLVideoElement>(null);
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const d = dialog.current;
    if (!d) return;
    if (open && !d.open) d.showModal();
    if (!open && d.open) d.close();
  }, [open]);

  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    let s: MediaStream | null = null;
    if (!navigator.mediaDevices?.getUserMedia) {
      queueMicrotask(() => setError('This browser can’t use the camera here. The camera needs HTTPS or localhost.'));
      return;
    }
    navigator.mediaDevices
      .getUserMedia({ video: { facingMode: { ideal: 'environment' }, width: { ideal: 2560 }, height: { ideal: 1440 } }, audio: false })
      .then((ms) => {
        if (cancelled) {
          ms.getTracks().forEach((t) => t.stop());
          return;
        }
        s = ms;
        setStream(ms);
        setError(null);
        if (video.current) video.current.srcObject = ms;
      })
      .catch((ex) => !cancelled && setError(cameraError(ex)));
    return () => {
      cancelled = true;
      s?.getTracks().forEach((t) => t.stop());
      setStream(null);
    };
  }, [open]);

  const capture = () => {
    const v = video.current;
    if (!v || !v.videoWidth) return;
    const canvas = document.createElement('canvas');
    canvas.width = v.videoWidth;
    canvas.height = v.videoHeight;
    canvas.getContext('2d')?.drawImage(v, 0, 0);
    canvas.toBlob(
      (blob) => {
        if (!blob) return;
        const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
        onCapture(new File([blob], `camera-${stamp}.jpg`, { type: 'image/jpeg' }));
        onClose();
      },
      'image/jpeg',
      0.92,
    );
  };

  return (
    <dialog ref={dialog} className="dialog camera-dialog" aria-labelledby="camera-title" onClose={onClose}>
      <div className="dialog-head">
        <h2 id="camera-title">Use camera</h2>
        <button type="button" className="icon-btn" onClick={onClose} aria-label="Close">
          <X aria-hidden />
        </button>
      </div>
      <div className="camera-frame">
        {error ? (
          <p className="notice error" role="alert">
            {error}
          </p>
        ) : (
          <video ref={video} autoPlay playsInline muted aria-label="Camera preview" />
        )}
      </div>
      <p className="hint">Fill the frame with the page, keep it flat and avoid your own shadow. The photo is only sent to your backend.</p>
      <div className="dialog-actions">
        <button type="button" className="btn" onClick={onClose}>
          Cancel
        </button>
        <button type="button" className="btn btn-primary" onClick={capture} disabled={!stream}>
          <Camera aria-hidden /> Capture
        </button>
      </div>
    </dialog>
  );
}
