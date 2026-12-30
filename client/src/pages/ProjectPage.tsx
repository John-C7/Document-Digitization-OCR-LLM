import { ArrowRight, BookOpen, CodeXml, FileText } from 'lucide-react';
import { useEffect, useState } from 'react';
import { Link } from 'react-router';
import { CopyButton } from '../components/CopyButton';
import { Method } from '../components/project/Method';
import { Results } from '../components/project/Results';
import { Teaser } from '../components/project/Teaser';
import { ThemeToggle } from '../components/ThemeToggle';
import { bestSingle, results, systemLabel } from '../lib/eval';
import { pct } from '../lib/format';
import { papers, samples, site } from '../site';

function Abstract() {
  const iam = results.datasets?.iam;
  const best = iam ? bestSingle(iam) : null;
  const rover = iam?.systems.rover;
  const cal = iam?.calibration;
  let measured = <>Measured results are in Section 2.</>;
  if (iam && best && rover) {
    const diff = rover.cer - best.score.cer;
    const verb = Math.abs(diff) < 0.0005 ? 'matches' : diff < 0 ? 'improves on' : 'falls short of';
    measured = (
      <>
        On a {iam.items}-line subset of the IAM test set, the ensemble {verb} the best single engine ({systemLabel(best.name)}):
        a character error rate of {pct(rover.cer)}% against {pct(best.score.cer)}%
        {cal ? <>, and the flagged words contain {pct(cal.errors_caught_by_flags, 0)}% of its word errors</> : null}. Full
        results, an ablation and a calibration analysis are in Section 2.
      </>
    );
  }
  return (
    <p className="abstract">
      Handwriting defeats single OCR engines in different ways, which suggests combining them. We describe a system that
      detects each text line once and reads the same line crops with four recognisers: PP-OCRv6, a CRNN-CTC model trained on
      IAM, Tesseract 5 and EasyOCR. Their readings are aligned and combined by ROVER word-level voting, and the winning share of
      the vote is kept as each word's confidence. Words below 0.6 are flagged. A large language model may then correct only the
      flagged words, choosing among the engines' alternatives, which limits the fluent rewrites that make unconstrained
      post-correction less faithful to the page. The system is open source and comes with a web studio that shows what every
      engine read, how the vote went and what the model changed, and exports plain text, Markdown, JSON, ALTO XML and searchable
      PDF. {measured}
    </p>
  );
}

const NAV = [
  ['abstract', 'Abstract'],
  ['method', 'Method'],
  ['results', 'Results'],
  ['samples', 'Samples'],
  ['limitations', 'Limitations'],
  ['citation', 'Citation'],
] as const;

function SampleCard({ id, title, description }: { id: string; title: string; description: string }) {
  const [broken, setBroken] = useState(false);
  return (
    <li className="sample-card">
      <Link to={`/studio?sample=${id}`} className="sample-link">
        <span className="sample-thumb" aria-hidden>
          {!broken && <img src={`/api/samples/${id}/image`} alt="" loading="lazy" onError={() => setBroken(true)} className={id.endsWith('_line') ? 'contain' : undefined} />}
        </span>
        <span className="sample-text">
          <span className="sample-title">{title}</span>
          <span className="sample-desc">{description}</span>
          <span className="sample-go">
            Open in the studio <ArrowRight size={14} aria-hidden />
          </span>
        </span>
      </Link>
    </li>
  );
}

export function ProjectPage() {
  useEffect(() => {
    document.title = site.title;
  }, []);
  const iamItems = results.datasets?.iam?.items;

  return (
    <>
      <a href="#main" className="skip-link">
        Skip to content
      </a>
      <header className="site-header">
        <div className="site-header-inner">
          <Link to="/" className="brand">
            {site.shortTitle}
          </Link>
          <nav aria-label="Sections" className="section-nav">
            <ul>
              {NAV.map(([id, label]) => (
                <li key={id}>
                  <a href={`#${id}`}>{label}</a>
                </li>
              ))}
            </ul>
          </nav>
          <div className="header-actions">
            <Link to="/studio" className="btn btn-quiet">
              Studio
            </Link>
            <ThemeToggle />
          </div>
        </div>
      </header>

      <main id="main" className="page">
        <section className="title-block" aria-labelledby="title">
          <p className="venue">{site.venue}</p>
          <h1 id="title">{site.title}</h1>
          <ul className="authors" aria-label="Authors">
            {site.authors.map((a) => (
              <li key={a}>{a}</li>
            ))}
          </ul>
          {site.affiliation && <p className="affiliation">{site.affiliation}</p>}
          <ul className="link-row" aria-label="Links">
            <li>
              <a className="btn" href={site.links.paper} target="_blank" rel="noreferrer">
                <FileText aria-hidden /> Paper
              </a>
            </li>
            <li>
              <a className="btn" href={site.links.implementation} target="_blank" rel="noreferrer">
                <BookOpen aria-hidden /> Implementation paper
              </a>
            </li>
            <li>
              <a className="btn" href={site.links.code} target="_blank" rel="noreferrer">
                <CodeXml aria-hidden /> Code
              </a>
            </li>
            <li>
              <Link className="btn btn-primary" to="/studio">
                Open the studio <ArrowRight aria-hidden />
              </Link>
            </li>
          </ul>
        </section>

        <Teaser />

        <section id="abstract" className="section prose" aria-labelledby="h-abstract">
          <h2 id="h-abstract">Abstract</h2>
          <Abstract />
        </section>

        <section id="method" className="section" aria-labelledby="h-method">
          <h2 id="h-method">
            <span className="sec-n">1</span> Method
          </h2>
          <Method />
        </section>

        <section id="results" className="section" aria-labelledby="h-results">
          <h2 id="h-results">
            <span className="sec-n">2</span> Results
          </h2>
          <Results />
        </section>

        <section id="samples" className="section" aria-labelledby="h-samples">
          <h2 id="h-samples">
            <span className="sec-n">3</span> Try a sample
          </h2>
          <p className="section-intro">Each sample opens in the studio, ready to digitize, with its ground truth filled in.</p>
          <ul className="sample-grid">
            {samples.map((s) => (
              <SampleCard key={s.id} {...s} />
            ))}
          </ul>
        </section>

        <section id="limitations" className="section prose" aria-labelledby="h-limitations">
          <h2 id="h-limitations">
            <span className="sec-n">4</span> Limitations
          </h2>
          <ul className="limits">
            <li>English-focused. Default production models and benchmarks target English handwriting; multilingual packs are experimental.</li>
            <li>Curved books and severe perspective. Planar deskew (±28°) handles tilted phone photos, but strongly curved spines can still merge lines.</li>
            <li>Legacy vs. v4.1 reader. The bundled v1 CRNN is uppercase-only; the HTR v4.1 Masked Conformer-CTC adds full mixed-case 95-symbol ASCII line reading.</li>
            <li>
              LLM correction can still invent words. That is why constrained mode exists and is the default: only flagged words
              may change, and edits elsewhere are reverted and counted.
            </li>
            <li>
              The published project-page evaluation uses a subset{iamItems ? ` of ${iamItems} lines` : ''}, so small differences
              between systems are within noise; full validation splits are tracked in <code>docs/models.md</code>.
            </li>
          </ul>
        </section>

        <section id="citation" className="section" aria-labelledby="h-citation">
          <h2 id="h-citation">
            <span className="sec-n">5</span> Citation
          </h2>
          <ol className="refs">
            {papers.map((p, i) => (
              <li key={p.key} className="ref">
                <p className="ref-line">
                  <span className="ref-n">[{i + 1}]</span> {site.authors.join(', ')}.{' '}
                  <a href={p.url} target="_blank" rel="noreferrer">
                    {p.title}
                  </a>
                  . <em>{p.venue}</em>.
                </p>
                <div className="bibtex">
                  <pre tabIndex={0} aria-label={`BibTeX for ${p.title}`}>
                    <code>{p.bibtex}</code>
                  </pre>
                  <CopyButton text={p.bibtex} label="Copy BibTeX" className="btn bib-copy" />
                </div>
              </li>
            ))}
          </ol>
        </section>
      </main>

      <footer className="site-footer">
        <div className="site-footer-inner">
          <p>{site.authors.join(', ')}.</p>
          <p>
            {site.licence ? <>Code under the {site.licence} licence · </> : null}v{site.version} ·{' '}
            <a href={site.links.code} target="_blank" rel="noreferrer">
              github.com/John-C7/Document-Digitization-OCR-LLM
            </a>
          </p>
        </div>
      </footer>
    </>
  );
}
