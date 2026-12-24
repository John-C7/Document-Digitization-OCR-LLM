import { useState } from 'react';
import { site, reported } from '../../site';
import {
  bestSingle,
  datasetLabel,
  datasetNames,
  results,
  systemLabel,
  type DatasetResults,
  type EvalScore,
} from '../../lib/eval';
import { ENGINES } from '../../lib/engines';
import { pct, pctSigned } from '../../lib/format';
import { CerBars } from '../charts/CerBars';
import { ReliabilityChart } from '../charts/ReliabilityChart';

const COLS: { key: keyof EvalScore; label: string }[] = [
  { key: 'cer', label: 'CER' },
  { key: 'wer', label: 'WER' },
  { key: 'cer_norm', label: 'CER norm.' },
  { key: 'wer_norm', label: 'WER norm.' },
];

/** Where the numbers came from: shown under every table of reproduced results. */
function Provenance({ d }: { d: DatasetResults }) {
  return (
    <p className="prov">
      Generated {results.generated} on {results.machine} · v{results.version}
      {results.commit ? <> · commit <code>{results.commit}</code></> : ' · commit not recorded'} · {d.items} items. Regenerate
      with <code>{results.command ?? site.evalCommand}</code>.
    </p>
  );
}

function engineKeys(d: DatasetResults) {
  const known = ENGINES.filter((e) => e in d.systems);
  const extra = Object.keys(d.systems).filter((k) => !known.includes(k as never) && !k.startsWith('rover'));
  return [...known, ...extra];
}

function SystemsTable({ name, d, n }: { name: string; d: DatasetResults; n: number }) {
  const singles = engineKeys(d);
  const rovers = ['rover_equal', 'rover_no_lexicon', 'rover'].filter((k) => k in d.systems);
  const all = [...singles, ...rovers];
  const best = Object.fromEntries(COLS.map((c) => [c.key, Math.min(...all.map((k) => d.systems[k][c.key] as number))]));
  const row = (k: string, i: number, first: boolean) => (
    <tr key={k} className={first && i === 0 ? 'midrule' : undefined}>
      <th scope="row">{k === 'rover' ? <strong>{systemLabel(k)}</strong> : systemLabel(k)}</th>
      {COLS.map((c) => {
        const v = d.systems[k][c.key] as number;
        return (
          <td key={c.key} className={`n${v === best[c.key] ? ' best' : ''}`}>
            {pct(v)}
          </td>
        );
      })}
    </tr>
  );
  return (
    <div className="table-block">
      <div className="table-wrap">
        <table className="booktabs">
          <caption>
            <strong>Table {n}.</strong> Character and word error rates (%) on the {datasetLabel(name, d)}, lower is better, pooled
            over the set. <em>Norm.</em> ignores case and punctuation. Best per column in bold.
          </caption>
          <thead>
            <tr>
              <th scope="col">System</th>
              {COLS.map((c) => (
                <th key={c.key} scope="col" className="n">
                  {c.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {singles.map((k) => row(k, 1, false))}
            {rovers.map((k, i) => row(k, i, true))}
          </tbody>
        </table>
      </div>
      <Provenance d={d} />
    </div>
  );
}

function AblationTable({ d, n }: { d: DatasetResults; n: number }) {
  if (!d.ablation || !d.systems.rover) return null;
  const full = d.systems.rover;
  const keys = ENGINES.filter((e) => `without_${e}` in d.ablation!);
  return (
    <div className="table-block">
      <div className="table-wrap">
        <table className="booktabs">
          <caption>
            <strong>Table {n}.</strong> Ablation: ROVER with one engine's vote removed (weight 0). Δ is the change in CER against
            ROVER with all engines; a positive Δ means the engine was helping.
          </caption>
          <thead>
            <tr>
              <th scope="col">Configuration</th>
              <th scope="col" className="n">CER</th>
              <th scope="col" className="n">Δ CER</th>
              <th scope="col" className="n">CER norm.</th>
              <th scope="col" className="n">Δ norm.</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">All engines</th>
              <td className="n">{pct(full.cer)}</td>
              <td className="n">–</td>
              <td className="n">{pct(full.cer_norm)}</td>
              <td className="n">–</td>
            </tr>
            {keys.map((e, i) => {
              const s = d.ablation![`without_${e}`];
              return (
                <tr key={e} className={i === 0 ? 'midrule' : undefined}>
                  <th scope="row">without {systemLabel(e)}</th>
                  <td className="n">{pct(s.cer)}</td>
                  <td className="n">{pctSigned(s.cer - full.cer)}</td>
                  <td className="n">{pct(s.cer_norm)}</td>
                  <td className="n">{pctSigned(s.cer_norm - full.cer_norm)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <Provenance d={d} />
    </div>
  );
}

function PreprocessTable({ d, n }: { d: DatasetResults; n: number }) {
  const off = d.preprocess_off;
  if (!off) return null;
  const keys = [...ENGINES.filter((e) => e in off && e in d.systems), ...(off.rover && d.systems.rover ? ['rover'] : [])];
  return (
    <div className="table-block">
      <div className="table-wrap">
        <table className="booktabs">
          <caption>
            <strong>Table {n}.</strong> Effect of preprocessing on CER (%). <em>Off</em> means no deskew, no illumination
            normalisation and Otsu binarisation. A positive Δ means preprocessing helped.
          </caption>
          <thead>
            <tr>
              <th scope="col">System</th>
              <th scope="col" className="n">With</th>
              <th scope="col" className="n">Off</th>
              <th scope="col" className="n">Δ</th>
            </tr>
          </thead>
          <tbody>
            {keys.map((k) => (
              <tr key={k} className={k === 'rover' ? 'midrule' : undefined}>
                <th scope="row">{systemLabel(k)}</th>
                <td className="n">{pct(d.systems[k].cer)}</td>
                <td className="n">{pct(off[k].cer)}</td>
                <td className="n">{pctSigned(off[k].cer - d.systems[k].cer)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Provenance d={d} />
    </div>
  );
}

function WeightSearch({ d, n }: { d: DatasetResults; n: number }) {
  const ws = d.weight_search;
  if (!ws) return null;
  const rows: [string, EvalScore][] = [
    ['ROVER, searched weights', ws.test_tuned],
    ['ROVER, default weights', ws.test_default],
    [`${systemLabel('paddle')} alone`, ws.test_paddle],
  ];
  return (
    <div className="table-block">
      <div className="table-wrap">
        <table className="booktabs">
          <caption>
            <strong>Table {n}.</strong> Engine weights searched on {ws.dev_items} development lines and scored on {ws.test_items}{' '}
            held-out lines. Searched weights:{' '}
            {Object.entries(ws.weights)
              .map(([e, w]) => `${systemLabel(e)} ${w}`)
              .join(', ')}
            .
          </caption>
          <thead>
            <tr>
              <th scope="col">System (held-out lines)</th>
              {COLS.map((c) => (
                <th key={c.key} scope="col" className="n">
                  {c.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map(([label, s]) => (
              <tr key={label}>
                <th scope="row">{label}</th>
                {COLS.map((c) => (
                  <td key={c.key} className="n">
                    {pct(s[c.key] as number)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Provenance d={d} />
    </div>
  );
}

function LlmTable({ d, n }: { d: DatasetResults; n: number }) {
  if (!d.llm || !Object.keys(d.llm).length) return null;
  return (
    <div className="table-block">
      <div className="table-wrap">
        <table className="booktabs">
          <caption>
            <strong>Table {n}.</strong> LLM correction of the ROVER consensus (%). Lines where the model failed keep the consensus.
          </caption>
          <thead>
            <tr>
              <th scope="col">Mode</th>
              {COLS.map((c) => (
                <th key={c.key} scope="col" className="n">
                  {c.label}
                </th>
              ))}
              <th scope="col" className="n">Failures</th>
            </tr>
          </thead>
          <tbody>
            {d.systems.rover && (
              <tr>
                <th scope="row">No correction (ROVER)</th>
                {COLS.map((c) => (
                  <td key={c.key} className="n">
                    {pct(d.systems.rover[c.key] as number)}
                  </td>
                ))}
                <td className="n">–</td>
              </tr>
            )}
            {Object.entries(d.llm).map(([mode, s], i) => (
              <tr key={mode} className={i === 0 ? 'midrule' : undefined}>
                <th scope="row">
                  {mode}
                  {s.model ? ` (${s.model})` : ''}
                </th>
                {COLS.map((c) => (
                  <td key={c.key} className="n">
                    {pct(s[c.key] as number)}
                  </td>
                ))}
                <td className="n">{s.failures}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Provenance d={d} />
    </div>
  );
}

function Calibration({ name, d }: { name: string; d: DatasetResults }) {
  const c = d.calibration;
  if (!c) return null;
  return (
    <figure className="figure chart-figure" aria-labelledby={`rel-cap-${name}`}>
      <div className="figure-split">
        <ReliabilityChart calibration={c} title={`Reliability of word confidence on the ${datasetLabel(name, d)}`} />
        <dl className="facts">
          <div>
            <dt>Words scored</dt>
            <dd className="num">{c.words}</dd>
          </div>
          <div>
            <dt>Expected calibration error</dt>
            <dd className="num">{c.ece.toFixed(3)}</dd>
          </div>
          <div>
            <dt>Flagged words (conf. &lt; 0.6)</dt>
            <dd className="num">
              {c.flagged} <span className="muted-note">({pct(c.flagged / Math.max(1, c.words), 0)}% of words)</span>
            </dd>
          </div>
          <div>
            <dt>Error rate, flagged / unflagged</dt>
            <dd className="num">
              {pct(c.flagged_error_rate)}% / {pct(c.unflagged_error_rate)}%
            </dd>
          </div>
          <div>
            <dt>Word errors inside the flags</dt>
            <dd className="num">{pct(c.errors_caught_by_flags)}%</dd>
          </div>
        </dl>
      </div>
      <figcaption id={`rel-cap-${name}`}>
        <strong>Figure 4.</strong> Reliability of ROVER word confidence on the {datasetLabel(name, d)}: the share of words read
        correctly in each confidence bin (bars, with the word count above; paler bars hold fewer words) against the diagonal of perfect calibration. Flagged
        words are the only ones constrained correction may change, so the share of word errors inside the flags is the ceiling on what it can fix.
      </figcaption>
      <Provenance d={d} />
    </figure>
  );
}

export function Results() {
  const names = datasetNames();
  const [active, setActive] = useState(names[0] ?? '');
  const d = results.datasets?.[active];
  let tables = 0;
  const tableNo = () => ++tables;

  return (
    <>
      <p className="lede">
        All numbers below are reproduced by the evaluation script on this code and are read from its output at build time. The
        numbers reported in the original papers are in their own table at the end; they describe earlier versions of the
        system, so the two sets are not directly comparable.
      </p>

      {names.length > 1 && (
        <div className="dataset-switch" role="group" aria-label="Dataset">
          <span className="field-label">Dataset</span>
          <div className="seg">
            {names.map((n) => (
              <button key={n} type="button" aria-pressed={n === active} onClick={() => setActive(n)}>
                {datasetLabel(n, results.datasets[n])}
              </button>
            ))}
          </div>
        </div>
      )}

      {d ? (
        <>
          <SystemsTable name={active} d={d} n={tableNo()} />
          <figure className="figure chart-figure" aria-labelledby="cer-cap">
            <CerBars
              title={`CER per system on the ${datasetLabel(active, d)}`}
              rows={[...engineKeys(d), ...['rover_equal', 'rover_no_lexicon', 'rover'].filter((k) => k in d.systems)].map((k) => ({
                key: k,
                label: k === 'rover' ? 'ROVER' : k === 'rover_equal' ? 'ROVER, equal w.' : k === 'rover_no_lexicon' ? 'ROVER, no lexicon' : systemLabel(k),
                value: d.systems[k].cer,
                norm: d.systems[k].cer_norm,
                engine: k.startsWith('rover') ? undefined : k,
                strong: k === 'rover',
              }))}
            />
            <figcaption id="cer-cap">
              <strong>Figure 3.</strong> CER per system (%), raw and normalised, from Table 1.
              {(() => {
                const b = bestSingle(d);
                const r = d.systems.rover;
                if (!b || !r) return null;
                const diff = r.cer - b.score.cer;
                const verb = Math.abs(diff) < 0.0005 ? 'matches' : diff < 0 ? 'is below' : 'is above';
                return ` ROVER ${verb} the best single engine (${systemLabel(b.name)}, ${pct(b.score.cer)}%) at ${pct(r.cer)}%.`;
              })()}
            </figcaption>
          </figure>
          {d.ablation && d.systems.rover && <AblationTable d={d} n={tableNo()} />}
          {d.preprocess_off && <PreprocessTable d={d} n={tableNo()} />}
          {d.weight_search && <WeightSearch d={d} n={tableNo()} />}
          {d.llm && Object.keys(d.llm).length > 0 && <LlmTable d={d} n={tableNo()} />}
          <Calibration name={active} d={d} />
        </>
      ) : (
        <p className="notice">No evaluation results yet. Run <code>{site.evalCommand}</code>.</p>
      )}

      <div className="table-block reported">
        <div className="table-wrap">
          <table className="booktabs">
            <caption>
              <strong>Table {tableNo()}. Reported, not reproduced.</strong> Error rates as reported in the original papers [1, 2] for the
              earlier (v1/v2) system. Kept separate from the reproduced results above.
            </caption>
            <thead>
              <tr>
                <th scope="col">Measure</th>
                <th scope="col">Condition</th>
                <th scope="col" className="n">Reported</th>
              </tr>
            </thead>
            <tbody>
              {reported.rows.map((r, i) => (
                <tr key={r.measure + r.condition} className={i > 0 && reported.rows[i - 1].measure !== r.measure ? 'midrule' : undefined}>
                  <th scope="row">{r.measure}</th>
                  <td>{r.condition}</td>
                  <td className="n">{Math.round(r.value * 100)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="prov">Source: {reported.source}, [1] JOITS 11(1), 2025 and [2] DigitalXplore Proceedings.</p>
      </div>
    </>
  );
}
