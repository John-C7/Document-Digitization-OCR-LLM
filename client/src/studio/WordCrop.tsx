import type { Box, Page } from '../api/types';

interface Props {
  page: Page;
  src: string;
  word: Box | null;
  line: Box;
  label: string;
}

const HEIGHT = 92; // px the crop is drawn at

function isValidBox(box: Box | null | undefined): box is Box {
  return (
    box != null &&
    box.length === 4 &&
    box.every((v) => typeof v === 'number' && Number.isFinite(v)) &&
    box[2] > box[0] &&
    box[3] > box[1]
  );
}

/** The ink of one word with its neighbours, cut from the page image and centred on the word.
 *  The image is positioned rather than re-encoded, so it is the same JPEG the viewer shows. */
export function WordCrop({ page, src, word, line, label }: Props) {
  const validPage = Number.isFinite(page.width) && Number.isFinite(page.height) && page.width > 0 && page.height > 0;
  const safeLine = isValidBox(line) ? line : null;
  const safeWord = isValidBox(word) ? word : null;
  const box = safeWord ?? safeLine;

  if (!validPage || !box || !src) {
    return (
      <div className="word-crop word-crop-empty" role="img" aria-label={label} style={{ height: HEIGHT }}>
        <span className="hint">Crop unavailable</span>
      </div>
    );
  }

  const refLine = safeLine ?? box;
  const lineH = Math.max(8, refLine[3] - refLine[1]);
  const k = Math.min(2.5, HEIGHT / (lineH * 1.35));
  const cx = (box[0] + box[2]) / 2;
  const top = (refLine[1] + refLine[3]) / 2 - HEIGHT / k / 2;
  return (
    <div className="word-crop" role="img" aria-label={label} style={{ height: HEIGHT }}>
      <img
        src={src}
        alt=""
        draggable={false}
        style={{ width: page.width * k, height: page.height * k, left: `calc(50% - ${cx * k}px)`, top: -top * k }}
      />
      <span
        className="word-crop-box"
        aria-hidden
        style={{
          left: `calc(50% - ${((box[2] - box[0]) * k) / 2 + 4}px)`,
          top: (box[1] - top) * k - 4,
          width: Math.max(1, (box[2] - box[0]) * k) + 8,
          height: Math.max(1, (box[3] - box[1]) * k) + 8,
        }}
      />
    </div>
  );
}
