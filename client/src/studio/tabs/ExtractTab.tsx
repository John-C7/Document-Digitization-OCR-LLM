import {
  Check,
  CircleAlert,
  Crosshair,
  LoaderCircle,
  Pencil,
  Plus,
  RotateCcw,
  Trash2,
  X,
} from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { api, ApiError } from '../../api/client';
import type {
  CustomFieldSpec,
  ExtractedField,
  ExtractionFieldType,
  Run,
  SourceLocation,
  VerificationStatus,
} from '../../api/types';
import { pct } from '../../lib/format';
import '../../styles/analytics.css';

interface Props {
  run: Run;
  onRun: (run: Run) => void;
  onJumpLocation?: (loc: SourceLocation) => void;
}

type FilterType = 'all' | ExtractionFieldType;

const FIELD_TYPES: ExtractionFieldType[] = [
  'title',
  'name',
  'date',
  'address',
  'reference_number',
  'key_value',
  'table',
  'custom',
];

const TYPE_LABEL: Record<FilterType, string> = {
  all: 'All',
  title: 'Title',
  name: 'Name',
  date: 'Date',
  address: 'Address',
  reference_number: 'Ref #',
  key_value: 'Key-value',
  table: 'Table',
  custom: 'Custom',
};

function formatError(ex: unknown): string {
  return ex instanceof ApiError ? ex.message : ex instanceof Error ? ex.message : String(ex);
}

function canJump(loc: SourceLocation | undefined): boolean {
  if (!loc) return false;
  return typeof loc.page === 'number' && (loc.line_id != null || loc.box != null);
}

export function ExtractTab({ run, onRun, onJumpLocation }: Props) {
  const runIdRef = useRef(run.id);
  const [includeTables, setIncludeTables] = useState(true);
  const [templatesState, setTemplatesState] = useState<{ runId: string; items: CustomFieldSpec[] } | null>(null);
  const [filterState, setFilterState] = useState<{ runId: string; type: FilterType }>({ runId: run.id, type: 'all' });
  const [busyExtractFor, setBusyExtractFor] = useState<string | null>(null);
  const [busyField, setBusyField] = useState<{ runId: string; fieldId: string } | null>(null);
  const [editing, setEditing] = useState<{ runId: string; fieldId: string; value: string } | null>(null);
  const [errorState, setErrorState] = useState<{ runId: string; message: string } | null>(null);

  useEffect(() => {
    runIdRef.current = run.id;
  }, [run.id]);

  const templates = useMemo(
    () => (templatesState?.runId === run.id ? templatesState.items : (run.extraction?.custom_specs ?? [])),
    [templatesState, run.id, run.extraction?.custom_specs],
  );
  const filterType: FilterType = filterState.runId === run.id ? filterState.type : 'all';
  const setFilterType = (type: FilterType) => setFilterState({ runId: run.id, type });
  const busyExtract = busyExtractFor === run.id;
  const busyFieldId = busyField?.runId === run.id ? busyField.fieldId : null;
  const editingFieldId = editing?.runId === run.id ? editing.fieldId : null;
  const editValue = editing?.runId === run.id ? editing.value : '';
  const error = errorState?.runId === run.id ? errorState.message : null;

  const extraction = run.extraction ?? null;

  const summary = useMemo(() => {
    if (extraction?.summary) return extraction.summary;
    const fields = extraction?.fields ?? [];
    const counts = { total: fields.length, verified: 0, edited: 0, rejected: 0, unverified: 0 };
    for (const f of fields) {
      if (f.verification_status === 'verified') counts.verified += 1;
      else if (f.verification_status === 'edited') counts.edited += 1;
      else if (f.verification_status === 'rejected') counts.rejected += 1;
      else counts.unverified += 1;
    }
    return { ...counts, by_type: {} as Record<string, number> };
  }, [extraction]);

  const countsByType = useMemo(() => {
    const map: Record<string, number> = {};
    for (const f of extraction?.fields ?? []) {
      map[f.field_type] = (map[f.field_type] ?? 0) + 1;
    }
    return map;
  }, [extraction]);

  const visibleFields = useMemo(() => {
    const fields = extraction?.fields ?? [];
    if (filterType === 'all') return fields;
    return fields.filter((f) => f.field_type === filterType);
  }, [extraction, filterType]);

  const addTemplate = () => {
    setTemplatesState({ runId: run.id, items: [...templates, { label: '', pattern: '', field_type: 'custom' }] });
  };

  const updateTemplate = (idx: number, patch: Partial<CustomFieldSpec>) => {
    setTemplatesState({
      runId: run.id,
      items: templates.map((t, i) => (i === idx ? { ...t, ...patch } : t)),
    });
  };

  const removeTemplate = (idx: number) => {
    setTemplatesState({ runId: run.id, items: templates.filter((_, i) => i !== idx) });
  };

  const runExtraction = async () => {
    const targetRunId = run.id;
    setErrorState(null);
    const cleanedSpecs: CustomFieldSpec[] = [];
    for (let i = 0; i < templates.length; i++) {
      const label = templates[i].label.trim();
      const pattern = templates[i].pattern.trim();
      if (!label || !pattern) {
        setErrorState({ runId: targetRunId, message: `Custom template #${i + 1} needs both a label and a regex pattern.` });
        return;
      }
      try {
        new RegExp(pattern);
      } catch {
        setErrorState({ runId: targetRunId, message: `Custom template "${label}" has an invalid regular expression.` });
        return;
      }
      cleanedSpecs.push({ label, pattern, field_type: 'custom' });
    }

    setBusyExtractFor(targetRunId);
    try {
      const updated = await api.extract(targetRunId, {
        include_tables: includeTables,
        ...(cleanedSpecs.length > 0 ? { custom_fields: cleanedSpecs } : {}),
      });
      if (runIdRef.current !== targetRunId) return;
      onRun(updated);
    } catch (ex) {
      if (runIdRef.current !== targetRunId) return;
      setErrorState({ runId: targetRunId, message: formatError(ex) });
    } finally {
      setBusyExtractFor((prev) => (prev === targetRunId ? null : prev));
    }
  };

  const verifyField = async (field: ExtractedField, status: VerificationStatus, value?: string) => {
    const targetRunId = run.id;
    setErrorState(null);
    setBusyField({ runId: targetRunId, fieldId: field.field_id });
    try {
      const updated = await api.verifyExtractedField(targetRunId, {
        field_id: field.field_id,
        status,
        ...(value !== undefined ? { value } : {}),
      });
      if (runIdRef.current !== targetRunId) return;
      setEditing((prev) => (prev?.runId === targetRunId ? null : prev));
      onRun(updated);
    } catch (ex) {
      if (runIdRef.current !== targetRunId) return;
      setErrorState({ runId: targetRunId, message: formatError(ex) });
    } finally {
      setBusyField((prev) => (prev?.runId === targetRunId && prev.fieldId === field.field_id ? null : prev));
    }
  };

  const startEdit = (field: ExtractedField) => {
    setEditing({ runId: run.id, fieldId: field.field_id, value: field.verified_value ?? field.value });
    setErrorState(null);
  };

  return (
    <div className="tab-body extract-tab">
      <div className="extract-controls">
        <div className="extract-actions">
          <button type="button" className="btn btn-primary btn-small" onClick={() => void runExtraction()} disabled={busyExtract}>
            {busyExtract && <LoaderCircle className="spin" aria-hidden />}
            {extraction ? 'Re-run Extraction' : 'Run Extraction'}
          </button>
          <label className="extract-check">
            <input
              type="checkbox"
              checked={includeTables}
              onChange={(e) => setIncludeTables(e.target.checked)}
              disabled={busyExtract}
            />
            Include tables
          </label>
        </div>
      </div>

      <details className="extract-templates">
        <summary>
          Custom field templates{templates.length > 0 ? ` (${templates.length})` : ''}
        </summary>
        <div className="extract-template-list">
          {templates.length === 0 ? (
            <p className="hint">Add regex templates to extract custom document fields (e.g., Invoice ID, VAT number).</p>
          ) : (
            templates.map((spec, idx) => (
              <div key={idx} className="extract-template-row">
                <input
                  type="text"
                  value={spec.label}
                  onChange={(e) => updateTemplate(idx, { label: e.target.value })}
                  placeholder="Field label"
                  aria-label={`Template ${idx + 1} label`}
                />
                <input
                  type="text"
                  className="pattern-input"
                  value={spec.pattern}
                  onChange={(e) => updateTemplate(idx, { pattern: e.target.value })}
                  placeholder="Regex pattern (e.g. INV-\d+)"
                  aria-label={`Template ${idx + 1} regex pattern`}
                  spellCheck={false}
                />
                <button
                  type="button"
                  className="icon-btn"
                  onClick={() => removeTemplate(idx)}
                  aria-label={`Remove template ${idx + 1}`}
                  title="Remove template"
                >
                  <Trash2 aria-hidden />
                </button>
              </div>
            ))
          )}
          <div className="extract-template-foot">
            <button type="button" className="btn btn-small" onClick={addTemplate}>
              <Plus aria-hidden /> Add template
            </button>
          </div>
        </div>
      </details>

      {error && (
        <div className="notice error" role="alert">
          <CircleAlert aria-hidden />
          <p>{error}</p>
        </div>
      )}

      {!extraction ? (
        <div className="extract-empty">
          <strong>No structured fields extracted yet</strong>
          <p>Click “Run Extraction” to pull titles, names, dates, addresses, reference numbers, tables, and custom fields from this run.</p>
        </div>
      ) : (
        <>
          <ul className="chips" aria-label="Extraction verification summary">
            <li className="chip">
              Total <b>{summary.total}</b>
            </li>
            <li className="chip">
              Verified <b>{summary.verified}</b>
            </li>
            <li className="chip">
              Edited <b>{summary.edited}</b>
            </li>
            <li className="chip">
              Rejected <b>{summary.rejected}</b>
            </li>
            <li className="chip">
              Unverified <b>{summary.unverified}</b>
            </li>
          </ul>

          <div className="extract-filters" role="group" aria-label="Filter fields by type">
            {(['all', ...FIELD_TYPES] as FilterType[]).map((t) => {
              const count = t === 'all' ? extraction.fields.length : (countsByType[t] ?? 0);
              return (
                <button
                  key={t}
                  type="button"
                  className="filter-pill"
                  aria-pressed={filterType === t}
                  onClick={() => setFilterType(t)}
                >
                  <span>{TYPE_LABEL[t]}</span>
                  <span className="filter-pill-count">{count}</span>
                </button>
              );
            })}
          </div>

          {visibleFields.length === 0 ? (
            <div className="extract-empty">
              <p>No fields match the selected filter ({TYPE_LABEL[filterType]}).</p>
            </div>
          ) : (
            <ul className="extract-list">
              {visibleFields.map((field) => {
                const isBusy = busyFieldId === field.field_id;
                const isEditing = editingFieldId === field.field_id;
                const activeValue = field.verified_value ?? field.value;
                const showOriginal = field.verified_value != null && field.verified_value !== field.value;
                const jumpable = Boolean(onJumpLocation && canJump(field.source_location));

                return (
                  <li key={field.field_id} className="field-card">
                    <div className="field-card-head">
                      <div className="field-card-title">
                        <span className="field-card-label">{field.label}</span>
                        <span className="type-badge">{field.field_type}</span>
                      </div>
                      <span className={`status-pill ${field.verification_status}`}>
                        {field.verification_status}
                      </span>
                    </div>

                    {isEditing ? (
                      <form
                        className="field-edit-row"
                        onSubmit={(e) => {
                          e.preventDefault();
                          if (!editValue.trim() || isBusy) return;
                          void verifyField(field, 'edited', editValue.trim());
                        }}
                      >
                        <input
                          type="text"
                          value={editValue}
                          maxLength={500}
                          onChange={(e) => setEditing({ runId: run.id, fieldId: field.field_id, value: e.target.value })}
                          onKeyDown={(e) => {
                            if (e.key === 'Escape') {
                              e.preventDefault();
                              setEditing(null);
                            }
                          }}
                          aria-label={`Edit value for ${field.label}`}
                          disabled={isBusy}
                          autoFocus
                        />
                        <div className="field-actions">
                          <button
                            type="submit"
                            className="btn btn-primary btn-small"
                            disabled={isBusy || !editValue.trim()}
                          >
                            {isBusy ? <LoaderCircle className="spin" aria-hidden /> : <Check aria-hidden />} Save
                          </button>
                          <button
                            type="button"
                            className="btn btn-small"
                            disabled={isBusy}
                            onClick={() => setEditing(null)}
                          >
                            Cancel
                          </button>
                        </div>
                      </form>
                    ) : (
                      <>
                        <div className="field-value">{activeValue || <em className="hint">(empty)</em>}</div>
                        {showOriginal && <div className="field-original">Extracted: {field.value}</div>}
                      </>
                    )}

                    {field.source_text && (
                      <div className="field-source" title="Matched source text">
                        {field.source_text}
                      </div>
                    )}

                    <div className="field-meta">
                      <span>
                        Conf. <strong>{pct(field.confidence, 0)}%</strong>
                      </span>
                      <span>
                        Uncertainty <strong>{pct(field.uncertainty, 0)}%</strong>
                      </span>
                      <span>
                        Method <strong>{field.extraction_method}</strong>
                      </span>
                      <span>
                        Page <strong>{field.source_location.page + 1}</strong>
                      </span>
                    </div>

                    {!isEditing && (
                      <div className="field-actions">
                        {jumpable && onJumpLocation && (
                          <button
                            type="button"
                            className="btn btn-small"
                            onClick={() => onJumpLocation(field.source_location)}
                          >
                            <Crosshair aria-hidden /> Jump
                          </button>
                        )}
                        <button
                          type="button"
                          className="btn btn-small"
                          disabled={isBusy || field.verification_status === 'verified'}
                          onClick={() => void verifyField(field, 'verified')}
                        >
                          {isBusy ? <LoaderCircle className="spin" aria-hidden /> : <Check aria-hidden />} Verify
                        </button>
                        <button
                          type="button"
                          className="btn btn-small"
                          disabled={isBusy}
                          onClick={() => startEdit(field)}
                        >
                          <Pencil aria-hidden /> Edit
                        </button>
                        <button
                          type="button"
                          className="btn btn-danger btn-small"
                          disabled={isBusy || field.verification_status === 'rejected'}
                          onClick={() => void verifyField(field, 'rejected')}
                        >
                          <X aria-hidden /> Reject
                        </button>
                        {field.verification_status !== 'unverified' && (
                          <button
                            type="button"
                            className="btn btn-quiet btn-small"
                            disabled={isBusy}
                            onClick={() => void verifyField(field, 'unverified')}
                          >
                            <RotateCcw aria-hidden /> Reset
                          </button>
                        )}
                      </div>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </>
      )}
    </div>
  );
}
