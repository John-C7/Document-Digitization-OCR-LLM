import { engineClass } from '../../lib/engines';

const STAGES = [
  { n: 1, name: 'Preprocessing', detail: 'deskew · illumination · CLAHE · Sauvola / Otsu' },
  { n: 2, name: 'Line detection', detail: 'one PP-OCRv6 detector pass per page' },
  { n: 3, name: 'Recognition', detail: 'four engines read the same line crops' },
  { n: 4, name: 'ROVER voting', detail: 'word slots, null votes, vote share = confidence' },
  { n: 5, name: 'Constrained LLM correction', detail: 'only flagged words may change' },
] as const;

const READERS = [
  { e: 'paddle', name: 'PP-OCRv6_medium_rec' },
  { e: 'crnn', name: 'CRNN-CTC (IAM)' },
  { e: 'tesseract', name: 'Tesseract 5 LSTM' },
  { e: 'easyocr', name: 'EasyOCR' },
];

/** The five stages as a flow diagram (HTML, no images), then one paragraph per stage. */
export function Method() {
  return (
    <>
      <figure className="figure method-figure" aria-labelledby="fig-method-cap">
        <ol className="flow" aria-label="Pipeline stages, in order">
          {STAGES.map((s) => (
            <li key={s.n} className={`flow-step${s.n === 3 ? ' wide' : ''}`}>
              <span className="flow-n" aria-hidden>
                {s.n}
              </span>
              <span className="flow-name">{s.name}</span>
              <span className="flow-detail">{s.detail}</span>
              {s.n === 3 && (
                <ul className="flow-readers" aria-label="Recognisers">
                  {READERS.map((r) => (
                    <li key={r.e} className={engineClass(r.e)}>
                      <span className={`eng-dot ${engineClass(r.e)}`} aria-hidden />
                      {r.name}
                    </li>
                  ))}
                </ul>
              )}
            </li>
          ))}
        </ol>
        <figcaption id="fig-method-cap">
          <strong>Figure 2.</strong> The v3 pipeline. Lines are detected once, so every recogniser reads exactly the same crops
          and their outputs can be aligned word by word. The result exports to TXT, Markdown, JSON, ALTO XML and searchable PDF.
        </figcaption>
      </figure>

      <ol className="stages">
        <li>
          <h3>Preprocessing</h3>
          <p>
            The page is deskewed with projection profiles: the ink mask is rotated through a range of angles and the angle whose
            row sums are most peaked wins, since text lines then line up with pixel rows. Uneven lighting from phone photos is
            flattened by dividing by an estimate of the paper, then CLAHE restores local contrast. A binary image is made with
            Sauvola's local threshold (the default, robust to stains and uneven ink) or Otsu's global one. Each recogniser reads
            the stage that suits it: PP-OCRv6 the deskewed colour page, the CRNN the enhanced page, EasyOCR the normalised page
            and Tesseract the binary one.
          </p>
        </li>
        <li>
          <h3>Line detection</h3>
          <p>
            Text lines are found once, with PP-OCRv6_medium_det from PaddleOCR 3.7. When the reading of a long line collapses
            (far fewer characters than its width suggests), the line is re-read in chunks cut at the widest gaps between words.
            Detecting once and sharing the crops is what makes the ensemble possible: the four readings of a line are readings of
            the same pixels.
          </p>
        </li>
        <li>
          <h3>Recognition by four engines</h3>
          <p>
            Each line crop is read by PP-OCRv6_medium_rec, by the project's own CRNN-CTC model trained on IAM, by Tesseract 5's
            LSTM recogniser and by EasyOCR. They fail in different places: the CRNN was trained on handwriting but knows only
            capitals, Tesseract was designed for print, and EasyOCR is a general scene-text reader. Each engine has a weight; an
            engine with weight 0 still reads, and its reading is shown, but it does not vote.
          </p>
        </li>
        <li>
          <h3>ROVER voting</h3>
          <p>
            The readings of a line are aligned into word slots. In each slot every engine votes, with its weight, for its word or
            for “no word here” (a null vote), and words are compared case-insensitively so a capitals-only engine can still
            agree. The winner's share of the vote is the word's confidence. Words under 0.6 are flagged: they are highlighted in
            the studio, and they are the only words the next stage may touch.
          </p>
        </li>
        <li>
          <h3>Constrained LLM correction</h3>
          <p>
            A language model (Gemini, or a local model served by Ollama) sees every line with the flagged words marked and the
            other engines' readings offered as alternatives. It may change only flagged words and must return the same lines;
            any edit to an unflagged word is reverted and counted. A free mode, which may rewrite anything, is kept for
            comparison, because a fluent rewrite is the most common way post-correction makes a transcription less faithful.
          </p>
        </li>
      </ol>
    </>
  );
}
