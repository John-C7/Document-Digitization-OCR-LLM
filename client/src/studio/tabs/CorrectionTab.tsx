import { CircleAlert, LoaderCircle, SpellCheck, Trash2 } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { api, ApiError, BackendDown } from '../../api/client';
import type { DiffOp, Health, Run } from '../../api/types';

interface Props {
  run: Run;
  health: Health | null;
  pageIndex: number;
  onRun: (run: Run) => void;
}

type Provider = 'gemini' | 'openai';

function Diff({ ops }: { ops: DiffOp[] }) {
  return (
    <p className="diff">
      {ops.map((op, i) => {
        const sp = i < ops.length - 1 ? ' ' : '';
        switch (op.op) {
          case 'equal':
            return <span key={i}>{op.text + sp}</span>;
          case 'delete':
            return (
              <span key={i}>
                <del>
                  <span className="visually-hidden">deleted: </span>
                  {op.before}
                </del>
                {sp}
              </span>
            );
          case 'insert':
            return (
              <span key={i}>
                <ins>
                  <span className="visually-hidden">inserted: </span>
                  {op.after}
                </ins>
                {sp}
              </span>
            );
          case 'replace':
            return (
              <span key={i}>
                <span className="replace">
                  <del>
                    <span className="visually-hidden">replaced: </span>
                    {op.before}
                  </del>
                  <span className="arrow" aria-label="with">
                    {' → '}
                  </span>
                  <ins>{op.after}</ins>
                </span>
                {sp}
              </span>
            );
        }
      })}
    </p>
  );
}

export function CorrectionTab({ run, health, pageIndex, onRun }: Props) {
  const llm = health?.llm;
  const [provider, setProvider] = useState<Provider>(llm?.provider ?? 'gemini');
  const [model, setModel] = useState<string | null>(null); // null = the provider's default
  const [mode, setMode] = useState<'constrained' | 'free'>('constrained');
  const [preset, setPreset] = useState('standard');
  const [vision, setVision] = useState(false);
  // Kept in component state only: never written to localStorage, the URL or the run.
  const [key, setKey] = useState('');
  const [busyState, setBusyState] = useState<{ runId: string; action: 'correct' | 'clear' } | null>(null);
  const [errorState, setErrorState] = useState<{ runId: string; message: string } | null>(null);
  const runIdRef = useRef(run.id);

  useEffect(() => {
    runIdRef.current = run.id;
  }, [run.id]);

  const busy = busyState?.runId === run.id ? busyState.action : null;
  const error = errorState?.runId === run.id ? errorState.message : null;

  const defaultModel = provider === 'gemini' ? llm?.gemini_model ?? '' : llm?.openai_model ?? '';
  const modelValue = model ?? defaultModel;
  const c = run.correction;
  const presets = health?.presets ?? ['standard', 'historical', 'form', 'tabular'];

  const submit = async () => {
    const targetRunId = run.id;
    setBusyState({ runId: targetRunId, action: 'correct' });
    setErrorState((prev) => (prev?.runId === targetRunId ? null : prev));
    try {
      const next = await api.correct(
        targetRunId,
        { mode, preset, provider, model: modelValue.trim(), vision },
        provider === 'gemini' ? key.trim() || undefined : undefined,
      );
      if (runIdRef.current !== targetRunId) return;
      onRun(next);
    } catch (ex) {
      if (runIdRef.current !== targetRunId) return;
      setErrorState({
        runId: targetRunId,
        message: ex instanceof BackendDown ? "Can't reach the backend." : ex instanceof ApiError ? ex.message : String(ex),
      });
    } finally {
      setBusyState((prev) => (prev?.runId === targetRunId ? null : prev));
    }
  };

  const clear = async () => {
    const targetRunId = run.id;
    setBusyState({ runId: targetRunId, action: 'clear' });
    setErrorState((prev) => (prev?.runId === targetRunId ? null : prev));
    try {
      const next = await api.clearCorrection(targetRunId);
      if (runIdRef.current !== targetRunId) return;
      onRun(next);
    } catch (ex) {
      if (runIdRef.current !== targetRunId) return;
      setErrorState({ runId: targetRunId, message: ex instanceof Error ? ex.message : String(ex) });
    } finally {
      setBusyState((prev) => (prev?.runId === targetRunId ? null : prev));
    }
  };

  const ops = c?.diffs[String(pageIndex)] ?? [];
  const rejectedReasons = Object.entries(c?.rejected_reasons ?? {}).filter(([, count]) => count > 0);
  const pageAudit = c?.audit?.[String(pageIndex)] ?? [];

  return (
    <div className="tab-body correction-tab">
      <form
        className="correct-form"
        onSubmit={(e) => {
          e.preventDefault();
          void submit();
        }}
      >
        <div className="field">
          <span className="field-label" id="prov-label">
            Provider
          </span>
          <div className="seg" role="radiogroup" aria-labelledby="prov-label">
            <button
              type="button"
              role="radio"
              aria-checked={provider === 'gemini'}
              onClick={() => {
                setProvider('gemini');
                setModel(null);
              }}
            >
              Gemini
            </button>
            <button
              type="button"
              role="radio"
              aria-checked={provider === 'openai'}
              onClick={() => {
                setProvider('openai');
                setModel(null);
              }}
            >
              Local (OpenAI-compatible)
            </button>
          </div>
          {provider === 'openai' && (
            <p className="hint">
              Any OpenAI-compatible server, such as Ollama. The backend uses <code>{llm?.openai_base_url ?? 'OPENAI_BASE_URL'}</code>.
            </p>
          )}
        </div>

        <div className="field">
          <label className="field-label" htmlFor="llm-model">
            Model
          </label>
          <input
            id="llm-model"
            type="text"
            value={modelValue}
            onChange={(e) => setModel(e.target.value)}
            placeholder={provider === 'openai' ? 'e.g. llama3.1:8b (a model you have pulled)' : 'gemini-2.5-flash'}
            autoComplete="off"
            spellCheck={false}
          />
        </div>

        <fieldset className="field mode-field">
          <legend className="field-label">Mode</legend>
          <label className={`mode-opt${mode === 'constrained' ? ' on' : ''}`}>
            <input type="radio" name="mode" value="constrained" checked={mode === 'constrained'} onChange={() => setMode('constrained')} />
            <span>
              <strong>Constrained</strong>
              <span className="hint">May change only flagged words.</span>
            </span>
          </label>
          <label className={`mode-opt${mode === 'free' ? ' on' : ''}`}>
            <input type="radio" name="mode" value="free" checked={mode === 'free'} onChange={() => setMode('free')} />
            <span>
              <strong>Free</strong>
              <span className="hint">May rewrite anything; for comparison.</span>
            </span>
          </label>
        </fieldset>

        <div className="field">
          <label className="field-label" htmlFor="llm-preset">
            Preset
          </label>
          <select id="llm-preset" value={preset} onChange={(e) => setPreset(e.target.value)}>
            {presets.map((p) => (
              <option key={p} value={p}>
                {p[0].toUpperCase() + p.slice(1)}
              </option>
            ))}
          </select>
        </div>

        <label className="switch">
          <input type="checkbox" checked={vision} onChange={(e) => setVision(e.target.checked)} />
          Send the page image <span className="hint">(needs a vision model)</span>
        </label>

        {provider === 'gemini' && (
          <div className="field">
            <label className="field-label" htmlFor="gemini-key">
              Gemini API key <span className="optional">optional</span>
            </label>
            <input
              id="gemini-key"
              type="password"
              value={key}
              onChange={(e) => setKey(e.target.value)}
              autoComplete="off"
              spellCheck={false}
              aria-describedby="key-hint"
              placeholder={llm?.gemini_key_configured ? 'Using the key configured on the backend' : 'Paste a key for this request'}
            />
            <p id="key-hint" className="hint">
              Sent as the <code>X-Gemini-Key</code> header for this request only, and never stored.
              {llm?.gemini_key_configured ? ' Leave it empty to use the backend’s key.' : ''}
            </p>
          </div>
        )}

        <button type="submit" className="btn btn-primary" disabled={busy != null}>
          {busy === 'correct' ? <LoaderCircle className="spin" aria-hidden /> : <SpellCheck aria-hidden />}
          {busy === 'correct' ? 'Correcting…' : c ? 'Correct again' : 'Correct'}
        </button>
      </form>

      {error && (
        <div className="notice error" role="alert">
          <CircleAlert aria-hidden />
          <p>{error}</p>
        </div>
      )}

      {c && (
        <section className="correction-result" aria-labelledby="h-corr">
          <div className="panel-title-row">
            <h3 id="h-corr" className="sub-title">
              Changes{' '}
              <span className="muted-note">
                · {c.mode}, {c.preset}
                {c.model ? `, ${c.model}` : ''}
                {c.vision ? ', with image' : ''}
              </span>
            </h3>
            <button type="button" className="btn btn-quiet btn-small btn-danger" onClick={clear} disabled={busy != null}>
              <Trash2 aria-hidden /> Clear correction
            </button>
          </div>
          <ul className="chips">
            <li className="chip">
              words changed <b>{c.changed_words}</b>
            </li>
            <li className="chip">
              flagged <b>{c.flagged_words}</b>
            </li>
            <li className="chip">
              reverted <b>{c.reverted}</b>
            </li>
            <li className="chip">
              time <b>{c.seconds.toFixed(1)} s</b>
            </li>
          </ul>
          {c.reverted > 0 && <p className="hint">Reverted: edits to unflagged words, undone because constrained mode doesn’t allow them.</p>}
          {rejectedReasons.length > 0 && (
            <div className="audit-reasons">
              <span className="field-label">Rejected reasons</span>
              <ul className="chips" aria-label="Rejected reasons">
                {rejectedReasons.map(([reason, count]) => (
                  <li key={reason} className="chip reason-chip">
                    {reason.replace(/_/g, ' ')} <b className="num">{count}</b>
                  </li>
                ))}
              </ul>
            </div>
          )}
          {c.notes.length > 0 && (
            <ul className="notes">
              {c.notes.map((n, i) => (
                <li key={i} className="notice warn">
                  <CircleAlert aria-hidden />
                  <span>{n}</span>
                </li>
              ))}
            </ul>
          )}
          {ops.length > 0 ? <Diff ops={ops} /> : <p className="empty-note">No changes on this page.</p>}
          <ul className="legend">
            <li>
              <del>struck through</del> removed
            </li>
            <li>
              <ins>underlined</ins> added
            </li>
            <li>
              <span className="replace">
                <del>before</del> → <ins>after</ins>
              </span>{' '}
              replaced
            </li>
          </ul>
          {pageAudit.length > 0 && (
            <details className="audit-details">
              <summary className="audit-summary">
                Correction audit trail <span className="hint num">({pageAudit.length})</span>
              </summary>
              <div className="audit-table-wrap">
                <table className="audit-table">
                  <thead>
                    <tr>
                      <th scope="col">Word ID</th>
                      <th scope="col">Original</th>
                      <th scope="col">Suggested</th>
                      <th scope="col">Applied</th>
                      <th scope="col">Status</th>
                      <th scope="col">Reason</th>
                    </tr>
                  </thead>
                  <tbody>
                    {pageAudit.map((entry, idx) => (
                      <tr key={`${entry.word_id}-${idx}`}>
                        <td className="num audit-id">{entry.word_id}</td>
                        <td>{entry.original || '—'}</td>
                        <td>{entry.suggested || '—'}</td>
                        <td>{entry.applied || '—'}</td>
                        <td>
                          <span className={`audit-status s-${entry.status}`}>
                            {entry.status.replace(/_/g, ' ')}
                          </span>
                        </td>
                        <td className="hint">{entry.rejection_reason ? entry.rejection_reason.replace(/_/g, ' ') : '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          )}
        </section>
      )}
    </div>
  );
}
