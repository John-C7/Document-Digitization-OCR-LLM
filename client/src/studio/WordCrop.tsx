import type { Box, Page } from '../api/types';

interface Props {
  page: Page;
  src: string;
  word: Box | null;
  line: Box;
  label: string;
}

const HEIGHT = 92; // px the crop is drawn at

/** The ink of one word with its neighbours, cut from the page image and centred on the word.
 *  The image is positioned rather than re-encoded, so it is the same JPEG the viewer shows. */
export function WordCrop({ page, src, word, line, label }: Props) {
  const box = word ?? line;
  const lineH = Math.max(8, line[3] - line[1]);
  const k = Math.min(2.5, HEIGHT / (lineH * 1.35));
  const cx = (box[0] + box[2]) / 2;
  const top = (line[1] + line[3]) / 2 - HEIGHT / k / 2;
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
          width: (box[2] - box[0]) * k + 8,
          height: (box[3] - box[1]) * k + 8,
        }}
      />
    </div>
  );
}
