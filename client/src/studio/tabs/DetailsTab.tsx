import type { Health, Run } from '../../api/types';
import { CopyButton } from '../../components/CopyButton';
import { engineClass } from '../../lib/engines';
import { dateTime, ms, stageName } from '../../lib/format';

interface Props {
  run: Run;
  health: Health | null;
  pageIndex: number;
  labels: (e: string) => string;
}

/** Everything needed to reproduce the run. */
export function DetailsTab({ run, health, pageIndex, labels }: Props) {
  const page = run.pages[pageIndex];
  const timings = Object.entries(page?.timings_ms ?? {});
  const max = Math.max(1, ...timings.map(([, v]) => v));
  const engines = run.options.engines;
  // versions recorded with the run (v3 runs); older runs fall back to the running backend's
  const status = (e: string) => run.engines?.find((x) => x.name === e) ?? health?.engines.find((x) => x.name === e);

  const reproducible = () =>
    JSON.stringify(
      {
        run_id: run.id,
        created_at: run.created_at,
        version: run.version,
        source: run.source,
        options: run.options,
        engines_used: run.engines_used,
        engines: engines.map((e) => {
          const s = status(e);
          return { name: e, label: s?.label ?? null, version: s?.version ?? null, model: s?.model ?? null, weight: run.options.weights[e] ?? null };
        }),
        pages: run.pages.map((p) => ({
          index: p.index,
          width: p.width,
          height: p.height,
          skew_deg: p.skew_deg,
          detector: p.detector,
          timings_ms: p.timings_ms,
        })),
        summary: run.summary,
      },
      null,
      2,
    );

  return (
    <div className="tab-body details-tab">
      <section aria-labelledby="h-timing">
        <h3 id="h-timing" className="sub-title">
          Timing{run.pages.length > 1 ? ` · page ${pageIndex + 1}` : ''}
        </h3>
        <ul className="timings">
          {timings.map(([k, v]) => (
            <li key={k} className={k.startsWith('read:') ? engineClass(k.slice(5)) : ''}>
              <span className="tm-name">{stageName(k, labels)}</span>
              <span className="tm-bar" aria-hidden>
                <span style={{ width: `${Math.max(0.5, (v / max) * 100)}%` }} />
              </span>
              <span className="tm-ms num">{ms(v)}</span>
            </li>
          ))}
        </ul>
        <p className="hint">The engines read in parallel, so their times overlap. Whole run: {run.summary.seconds.toFixed(2)} s.</p>
      </section>

      {page && (
        <section aria-labelledby="h-page">
          <h3 id="h-page" className="sub-title">
            Page
          </h3>
          <dl className="facts">
            <div>
              <dt>Detector</dt>
              <dd>{page.detector}</dd>
            </div>
            <div>
              <dt>Skew angle</dt>
              <dd>{page.skew_deg.toFixed(1)}°</dd>
            </div>
            <div>
              <dt>Image size</dt>
              <dd>
                {page.width} × {page.height} px
              </dd>
            </div>
            <div>
              <dt>Pages in run</dt>
              <dd>{run.pages.length}</dd>
            </div>
            {Array.isArray(page.tables) &&
              page.tables.some((t) => typeof t.rows === 'number' && t.rows > 0 && typeof t.cols === 'number' && t.cols > 0) && (
                <div>
                  <dt>Detected tables</dt>
                  <dd>
                    {
                      page.tables.filter(
                        (t) => typeof t.rows === 'number' && t.rows > 0 && typeof t.cols === 'number' && t.cols > 0,
                      ).length
                    }
                  </dd>
                </div>
              )}
          </dl>
        </section>
      )}

      <section aria-labelledby="h-engines">
        <h3 id="h-engines" className="sub-title">
          Engines
        </h3>
        <div className="table-wrap">
          <table className="booktabs">
            <thead>
              <tr>
                <th scope="col">Engine</th>
                <th scope="col">Version</th>
                <th scope="col">Model</th>
                <th scope="col" className="n">
                  Weight
                </th>
              </tr>
            </thead>
            <tbody>
              {engines.map((e) => {
                const s = status(e);
                return (
                  <tr key={e}>
                    <th scope="row">
                      <span className={`eng-dot ${engineClass(e)}`} aria-hidden />
                      {labels(e)}
                    </th>
                    <td className="mono small">{s?.version ?? '–'}</td>
                    <td className="mono small">{s?.model ?? '–'}</td>
                    <td className="n">{(run.options.weights[e] ?? 1).toFixed(2)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="hint">{run.engines ? "Versions and models recorded with this run." : "Versions and models are those of the running backend (this run predates version recording)."}</p>
      </section>

      <section aria-labelledby="h-options">
        <h3 id="h-options" className="sub-title">
          Options and identity
        </h3>
        <dl className="facts">
          <div>
            <dt>Deskew</dt>
            <dd>{run.options.preprocess.deskew ? 'on' : 'off'}</dd>
          </div>
          <div>
            <dt>Illumination normalisation</dt>
            <dd>{run.options.preprocess.normalize_illumination ? 'on' : 'off'}</dd>
          </div>
          <div>
            <dt>Binarisation</dt>
            <dd>{run.options.preprocess.binarization}</dd>
          </div>
          <div>
            <dt>Source</dt>
            <dd>
              {run.source.name} ({run.source.kind})
            </dd>
          </div>
          <div>
            <dt>Run id</dt>
            <dd>{run.id}</dd>
          </div>
          <div>
            <dt>Created</dt>
            <dd>{dateTime(run.created_at)}</dd>
          </div>
          <div>
            <dt>Version</dt>
            <dd>{run.version}</dd>
          </div>
        </dl>
      </section>

      <CopyButton text={reproducible} label="Copy as JSON" className="btn" />
    </div>
  );
}
