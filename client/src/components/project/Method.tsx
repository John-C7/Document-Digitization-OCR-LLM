import { engineClass } from '../../lib/engines';

const STAGES = [
  { n: 1, name: 'Preprocessing', detail: 'perspective · ±28° deskew · CLAHE · Sauvola / Otsu' },
  { n: 2, name: 'Detection & Layout', detail: 'ONNX PP-OCRv6_small_det · edge filter · Sobel rescue · tables' },
  { n: 3, name: 'Routing & Recognition', detail: '5-feature visual router · 3-way cascade · 4-tier cache' },
  { n: 4, name: 'ROVER Consensus', detail: 'Levenshtein alignment · null votes · lexicon bonus · risk' },
  { n: 5, name: 'Post-Processing & Review', detail: 'SymSpell dict · coherence · constrained LLM · Studio' },
] as const;

const READERS = [
  { e: 'paddle', name: 'PP-OCRv6_medium_rec' },
  { e: 'crnn', name: 'HTR v4.1 Conformer-CTC' },
  { e: 'tesseract', name: 'Tesseract 5 LSTM' },
  { e: 'easyocr', name: 'EasyOCR' },
];

/** The five pipeline stages (Figure 2) and core model architectures (Figure 3) as clean HTML/CSS diagrams. */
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
          <strong>Figure 2.</strong> End-to-end digitization pipeline. Lines are detected once with a cached ONNX detector,
          routed by visual typography features across shared crops, and cached across a 4-tier local SQLite WAL store.
          Approved edits always pass through the single canonical final text (<code>review.final_lines</code>) before
          exporting to TXT, Markdown, JSON, CSV, ALTO XML, PAGE XML, or digitized PDF.
        </figcaption>
      </figure>

      <figure className="figure method-figure" aria-labelledby="fig-models-cap">
        <div className="arch-grid" role="group" aria-label="Core model architectures">
          <div className="arch-card arch-det">
            <div className="arch-head">
              <span className="arch-tag">Detector</span>
              <h3>PP-OCRv6_small_det (ONNX)</h3>
            </div>
            <ol className="arch-blocks">
              <li>
                <span className="arch-step">Input</span>
                <span className="arch-spec">(1, 3, H32, W32) · long side ≤ 2048 px</span>
              </li>
              <li>
                <span className="arch-step">DBNet</span>
                <span className="arch-spec">Cached singleton ORT · ORT_ENABLE_ALL</span>
              </li>
              <li>
                <span className="arch-step">Postprocess</span>
                <span className="arch-spec">thresh 0.2 · box 0.45 · unclip 1.6</span>
              </li>
              <li>
                <span className="arch-step">Safety gates</span>
                <span className="arch-spec">3-condition edge filter · &lt;30% Sobel rescue</span>
              </li>
            </ol>
          </div>

          <div className="arch-card arch-router">
            <div className="arch-head">
              <span className="arch-tag">Router</span>
              <h3>Visual Line Router</h3>
            </div>
            <ol className="arch-blocks">
              <li>
                <span className="arch-step">Normalize</span>
                <span className="arch-spec">H = 48 px · Otsu ink mask (~2–3 ms/line)</span>
              </li>
              <li>
                <span className="arch-step">5 features</span>
                <span className="arch-spec">stroke CV · height CV · wobble · gaps · slant</span>
              </li>
              <li>
                <span className="arch-step">Classifier</span>
                <span className="arch-spec">frozen logistic reg · 0.70/0.15/0.15 smooth</span>
              </li>
              <li>
                <span className="arch-step">3-way route</span>
                <span className="arch-spec">printed_only · htr_first · ensemble</span>
              </li>
            </ol>
          </div>

          <div className="arch-card arch-htr arch-wide">
            <div className="arch-head">
              <span className="arch-tag">HTR v4.1</span>
              <h3>MaskedConformerHTR (line-level, 95 ASCII + blank)</h3>
            </div>
            <ol className="arch-blocks arch-blocks-htr">
              <li>
                <span className="arch-step">Inputs</span>
                <span className="arch-spec">(B, 1, 64, W) + key_padding_mask (B, W/4)</span>
              </li>
              <li>
                <span className="arch-step">MaskedStem</span>
                <span className="arch-spec">ResNet · MaskedGroupNorm2d(8g) · MaskedSE · 4× stride</span>
              </li>
              <li>
                <span className="arch-step">Conformer ×6</span>
                <span className="arch-spec">d=320 · 8 heads · RoPE · FFN=1280 · DWConv k=15</span>
              </li>
              <li>
                <span className="arch-step">Self-Cond CTC</span>
                <span className="arch-spec">aux heads at L2 &amp; L4 projected back into encoder</span>
              </li>
              <li>
                <span className="arch-step">Hybrid INT8</span>
                <span className="arch-spec">INT8 Linear/MatMul (15.9 MB) · FP32 Conv &amp; norms</span>
              </li>
              <li>
                <span className="arch-step">Beam-20 Decoder</span>
                <span className="arch-spec">blank-run collapse · pruned · near-tie lexicon</span>
              </li>
            </ol>
          </div>
        </div>
        <figcaption id="fig-models-cap">
          <strong>Figure 3.</strong> Core inference models. <code>MaskedGroupNorm2d</code> keeps every normalization step
          invariant to batch padding, dynamic INT8 shrinks linear weights from 60.4 MB to 15.9 MB while keeping convolutions
          and norms in FP32, and the blank-run-collapsed beam-20 decoder applies near-tie lexicon rescoring strictly on
          unnormalized CTC log-probabilities. Full Mermaid schematics live in <code>docs/architecture.md</code> and{' '}
          <code>docs/models.md</code>.
        </figcaption>
      </figure>

      <ol className="stages">
        <li>
          <h3>Preprocessing</h3>
          <p>
            The page undergoes quality diagnostics, optional conservative perspective correction, and a 3-stage
            coarse-to-fine projection deskew searching up to ±28° (coarse 2° at 600 px, medium 0.5° and fine 0.1° at
            1000 px) with peak-ratio guards so upright scans stay untouched. Uneven lighting is flattened by dividing by an
            estimated paper background, CLAHE restores local contrast, and Sauvola or Otsu builds the binary view.
          </p>
        </li>
        <li>
          <h3>Line detection, layout &amp; tables</h3>
          <p>
            A cached native ONNX Runtime <code>PP-OCRv6_small_det</code> session detects line boxes once per page (long side
            capped at 2048 px to preserve thin handwriting strokes). A 3-condition edge-mark filter drops border artifacts
            without losing tiny glyphs, and a coverage-gated Sobel rescue catches ink bands below 30% primary coverage.
            Gutter analysis recovers multi-column reading order and opt-in row-voting handles borderless tables with
            spanning cells.
          </p>
        </li>
        <li>
          <h3>Visual routing, caching &amp; concurrent recognition</h3>
          <p>
            A pure OpenCV/NumPy router extracts five visual typography features at height 48 px to send confident printed
            lines to PP-OCRv6, clean handwriting to HTR v4.1 (<code>MaskedConformerHTR</code>, hybrid INT8, mixed-case
            95-symbol ASCII), and ambiguous lines to the ensemble. Post-detection widest-first (LPT) threads share a
            non-spinning 1-thread ORT session alongside a 4-tier local SQLite WAL cache (exact, verified boilerplate,
            redacted decisions, and per-writer adaptation).
          </p>
        </li>
        <li>
          <h3>ROVER voting</h3>
          <p>
            Multiple readings of each line are aligned into word slots with null votes suppressing single-engine insertions
            and a lexicon bonus breaking spelling ties. Each word records raw engine confidences, agreement, calibrated
            confidence, flag reasons, and a risk score. Words below 0.6 are highlighted for optional post-processing and
            human proofreading.
          </p>
        </li>
        <li>
          <h3>Post-processing &amp; human-in-the-loop review</h3>
          <p>
            Optional local passes include a frequency-tiered SymSpell dictionary with OCR visual-confusion distance
            (protecting numbers, units, code tokens, and proper nouns) and n-gram coherence rescoring. Constrained LLM
            correction (Gemini or local Ollama) may modify only flagged words with an audit trail. Human edits in the
            Studio override both OCR and LLM in the single canonical final text.
          </p>
        </li>
      </ol>
    </>
  );
}
