import type { EngineName } from '../api/types';

export const ENGINES: EngineName[] = ['paddle', 'crnn', 'tesseract', 'easyocr'];

// Fallback labels for when /api/health hasn't answered (the project page, a stored run).
export const ENGINE_LABEL: Record<string, string> = {
  paddle: 'PP-OCRv6',
  crnn: 'CRNN-CTC',
  tesseract: 'Tesseract 5',
  easyocr: 'EasyOCR',
};

export const engineLabel = (name: string) => ENGINE_LABEL[name] ?? name;

/** CSS class that sets --e to the engine's colour token. */
export const engineClass = (name: string) => (name in ENGINE_LABEL ? `e-${name}` : '');
