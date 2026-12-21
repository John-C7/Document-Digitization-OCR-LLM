import { Check, CircleAlert, Delete, LoaderCircle, RotateCcw, X } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { CorrectionAuditEntry, ReviewOp, Run, Stage } from '../api/types';
import { engineClass } from '../lib/engines';
import { confClass, dateTime, pct } from '../lib/format';
import { addrKey, describe, finalWord, llmWord, type WordAddr } from '../lib/review';
import { WordCrop } from '../studio/WordCrop';

export interface WordInspectorProps {
  run: Run;
  pageIndex: number;
  lineId: number;
  wordIndex: number;
  stage: Stage;
  labels: (e: string) => string;
  draft?: string;
  onDraftChange?: (text: string | null) => void;
  onSaveWord?: (op: ReviewOp, label: string, inverse: ReviewOp) => Promise<void>;
  onClose?: () => void;
}

export function WordInspector({
  run,
  pageIndex,
  lineId,
  wordIndex,
  stage,
  labels,
  draft,
  onDraftChange,
  onSaveWord,
  onClose,
}: WordInspectorProps) {
  const [localDrafts, setLocalDrafts] = useState<Record<string, string>>({});
  const [savingFor, setSavingFor] = useState<string | null>(null);
  const [errorState, setErrorState] = useState<{ runId: string; message: string } | null>(null);
  const runIdRef = useRef(run.id);

  useEffect(() => {
    runIdRef.current = run.id;
  }, [run.id]);

  const saving = savingFor === run.id;
  const error = errorState?.runId === run.id ? errorState.message : null;

  const page = run.pages[pageIndex];
  const li = page ? page.lines.findIndex((l) => l.id === lineId) : -1;
  const line = li >= 0 && page ? page.lines[li] : undefined;
  const word = line ? line.words[wordIndex] : undefined;

  if (!page || !line || !word) {
    return (
      <section className="word-inspector" aria-label="Word inspector">
        <header className="wi-head">
          <h3 className="wi-title">Word inspector</h3>
          {onClose && (
            <button type="button" className="icon-btn" onClick={onClose} aria-label="Close word inspector">
              <X size={16} aria-hidden />
            </button>
          )}
        </header>
        <p className="empty-note">Select a word in the transcript or on the page to inspect its OCR votes.</p>
      </section>
    );
  }

  const addr: WordAddr = { page: pageIndex, line: lineId, li, word: wordIndex };
  const key = addrKey(addr);
  const scopedKey = `${run.id}:${key}`;
  const savedText = finalWord(run, addr);
  const decision = run.review?.decisions[key];
  const llmSuggestion = llmWord(run, addr);
  const auditEntry: CorrectionAuditEntry | undefined = run.correction?.audit?.[String(pageIndex)]?.find(
    (entry) => entry.line_id === lineId && entry.word_index === wordIndex,
  );

  const controlled = onDraftChange !== undefined;
  const currentDraft = controlled ? draft : localDrafts[scopedKey];
  const inputValue = currentDraft ?? savedText;
  const isDirty = currentDraft !== undefined && currentDraft !== savedText;

  const setDraftValue = (next: string | null) => {
    if (controlled) {
      onDraftChange(next === savedText ? null : next);
      return;
    }
    setLocalDrafts((prev) => {
      if (next === null || next === savedText) {
        if (!(scopedKey in prev)) return prev;
        const copy = { ...prev };
        delete copy[scopedKey];
        return copy;
      }
      return { ...prev, [scopedKey]: next };
    });
  };

  const inverseOp: ReviewOp = decision
    ? {
        page: pageIndex,
        line: lineId,
        word: wordIndex,
        action: decision.action,
        ...(decision.action === 'edit' ? { text: decision.text } : {}),
      }
    : { page: pageIndex, line: lineId, word: wordIndex, action: 'clear' };

  const runSave = async (op: ReviewOp, label: string, clearDraftOnSuccess = true) => {
    if (!onSaveWord || saving) return;
    const targetRunId = run.id;
    setSavingFor(targetRunId);
    setErrorState((prev) => (prev?.runId === targetRunId ? null : prev));
    try {
      await onSaveWord(op, label, inverseOp);
      if (runIdRef.current !== targetRunId) return;
      if (clearDraftOnSuccess) setDraftValue(null);
    } catch (ex) {
      if (runIdRef.current !== targetRunId) return;
      setErrorState({ runId: targetRunId, message: ex instanceof Error ? ex.message : String(ex) });
    } finally {
      setSavingFor((prev) => (prev === targetRunId ? null : prev));
    }
  };

  const handleSave = () => {
    const normalized = inputValue.trim().replace(/\s+/g, ' ');
    if (normalized === savedText) {
      void runSave(
        { page: pageIndex, line: lineId, word: wordIndex, action: 'accept' },
        `Confirm “${savedText || '(removed)'}”`,
      );
    } else {
      void runSave(
        { page: pageIndex, line: lineId, word: wordIndex, action: 'edit', text: normalized },
        `Edit “${savedText || '(removed)'}” → “${normalized || '(removed)'}”`,
      );
    }
  };

  const handleConfirm = () => {
    void runSave(
      { page: pageIndex, line: lineId, word: wordIndex, action: 'accept' },
      `Confirm “${savedText || '(removed)'}”`,
    );
  };

  const handleRemove = () => {
    void runSave(
      { page: pageIndex, line: lineId, word: wordIndex, action: 'edit', text: '' },
      `Remove “${savedText || '(removed)'}”`,
    );
  };

  const cropStage = page.images[stage] ? stage : 'original';
  const cropSrc = page.images[cropStage] ?? page.images.original;
  const flagReasons = word.flag_reasons ?? [];
  const engines = run.engines_used;

  return (
    <section className="word-inspector" aria-labelledby="wi-heading">
      <header className="wi-head">
        <div>
          <p className="wi-meta hint num">
            Page {pageIndex + 1} · Line {li + 1} · Word {wordIndex + 1}
          </p>
          <h3 id="wi-heading" className="wi-title">
            <span>{savedText || <em className="hint">(removed)</em>}</span>
            <span className={`wi-conf num ${confClass(word.conf)}`}>{pct(word.conf, 0)}%</span>
            {isDirty && <span className="draft-badge">Unsaved draft</span>}
          </h3>
        </div>
        {onClose && (
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Close word inspector">
            <X size={16} aria-hidden />
          </button>
        )}
      </header>

      <div className="wi-crop">
        <WordCrop
          page={page}
          src={cropSrc}
          word={word.box}
          line={line.box}
          label={`Cropped ${cropStage} image for word “${savedText || word.text || 'unknown'}”`}
        />
        <span className="wi-crop-caption hint">Image stage: {cropStage}</span>
      </div>

      <div className="wi-block">
        <h4 className="field-label">Engine votes</h4>
        <div className="wi-table-wrap">
          <table className="wi-table">
            <thead>
              <tr>
                <th scope="col">Engine</th>
                <th scope="col">Vote</th>
                <th scope="col" className="num">
                  Raw conf.
                </th>
                <th scope="col" className="wi-win-col">
                  Win
                </th>
              </tr>
            </thead>
            <tbody>
              {engines.map((e) => {
                const present = e in word.votes;
                const vote = word.votes[e];
                const rawConf = word.raw_confs?.[e];
                const won = word.support.includes(e);
                return (
                  <tr key={e} className={won ? 'is-win' : undefined}>
                    <td>
                      <span className={`eng-dot ${engineClass(e)}`} aria-hidden />
                      {labels(e)}
                    </td>
                    <td className="wi-vote">
                      {!present ? (
                        <span className="hint">— (skipped)</span>
                      ) : vote == null ? (
                        <span className="hint">— (no word)</span>
                      ) : (
                        vote
                      )}
                    </td>
                    <td className="num">{typeof rawConf === 'number' && Number.isFinite(rawConf) ? `${pct(rawConf, 0)}%` : '–'}</td>
                    <td className="wi-win-col">{won ? <Check size={14} aria-label="Won vote" /> : null}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="wi-block">
        <h4 className="field-label">ROVER ensemble</h4>
        <dl className="wi-metrics">
          <div>
            <dt>Winning text</dt>
            <dd>{word.text || '—'}</dd>
          </div>
          <div>
            <dt>Vote share</dt>
            <dd className="num">{pct(word.conf, 0)}%</dd>
          </div>
          <div>
            <dt>Agreement</dt>
            <dd className="num">{word.agreement != null ? `${pct(word.agreement, 0)}%` : '–'}</dd>
          </div>
          {word.calibrated_conf != null && (
            <div>
              <dt>Calibrated conf.</dt>
              <dd className="num">{pct(word.calibrated_conf, 0)}%</dd>
            </div>
          )}
          {word.risk_score != null && (
            <div>
              <dt>Risk score</dt>
              <dd className="num">{pct(word.risk_score, 0)}%</dd>
            </div>
          )}
        </dl>
        {flagReasons.length > 0 && (
          <ul className="wi-reasons" aria-label="Flag reasons">
            {flagReasons.map((reason) => (
              <li key={reason} className="reason-chip">
                {reason.replace(/_/g, ' ')}
              </li>
            ))}
          </ul>
        )}
      </div>

      {(llmSuggestion !== null || auditEntry) && (
        <div className="wi-block wi-audit">
          <h4 className="field-label">LLM suggestion &amp; audit</h4>
          {llmSuggestion !== null && (
            <p className="wi-line">
              <span className="hint">Suggested reading:</span>{' '}
              <strong>{llmSuggestion === '' ? '(dropped)' : llmSuggestion}</strong>
            </p>
          )}
          {auditEntry && (
            <div className="wi-audit-card">
              <div className="wi-audit-head">
                <span className={`audit-status s-${auditEntry.status}`}>{auditEntry.status.replace(/_/g, ' ')}</span>
                <span className="hint">
                  {[auditEntry.provider, auditEntry.model].filter(Boolean).join(' · ') || auditEntry.source}
                </span>
              </div>
              <dl className="wi-metrics">
                <div>
                  <dt>Suggested</dt>
                  <dd>{auditEntry.suggested || '—'}</dd>
                </div>
                <div>
                  <dt>Applied</dt>
                  <dd>{auditEntry.applied || '—'}</dd>
                </div>
              </dl>
              {auditEntry.rejection_reason && (
                <p className="wi-rejection hint">
                  Rejection reason: <strong>{auditEntry.rejection_reason.replace(/_/g, ' ')}</strong>
                </p>
              )}
            </div>
          )}
        </div>
      )}

      <div className="wi-block wi-review">
        <h4 className="field-label">Human review</h4>
        <p className="wi-line">
          <span className={decision ? 'review-state done' : 'review-state'}>
            {decision && <Check size={14} aria-hidden />} {describe(run, addr)}
          </span>
          {decision?.at && <span className="hint"> · {dateTime(decision.at)}</span>}
        </p>
      </div>

      {onSaveWord && (
        <form
          className="wi-edit"
          onSubmit={(e) => {
            e.preventDefault();
            handleSave();
          }}
        >
          <div className="wi-edit-head">
            <label className="field-label" htmlFor="inspector-edit-input">
              Edit word
            </label>
            {isDirty && <span className="draft-badge">Unsaved draft</span>}
          </div>
          <input
            id="inspector-edit-input"
            type="text"
            value={inputValue}
            maxLength={100}
            spellCheck={false}
            autoComplete="off"
            onChange={(e) => setDraftValue(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Escape') {
                setDraftValue(null);
                e.currentTarget.blur();
              }
            }}
          />
          <div className="wi-actions">
            <button type="submit" className="btn btn-primary btn-small" disabled={saving}>
              {saving ? <LoaderCircle className="spin" aria-hidden /> : <Check aria-hidden />} Save
            </button>
            <button type="button" className="btn btn-small" onClick={handleConfirm} disabled={saving}>
              <Check aria-hidden /> Confirm
            </button>
            <button type="button" className="btn btn-small btn-quiet" onClick={handleRemove} disabled={saving}>
              <Delete aria-hidden /> Remove
            </button>
            <button
              type="button"
              className="btn btn-small btn-quiet"
              onClick={() => setDraftValue(null)}
              disabled={saving || !isDirty}
            >
              <RotateCcw aria-hidden /> Discard draft
            </button>
          </div>
          {error && (
            <div className="notice error" role="alert">
              <CircleAlert aria-hidden />
              <p>{error}</p>
            </div>
          )}
        </form>
      )}
    </section>
  );
}
