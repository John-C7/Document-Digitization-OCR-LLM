import { CircleAlert, History, Keyboard, LoaderCircle, TriangleAlert, X } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link, useMatch, useNavigate, useSearchParams } from 'react-router';
import { api, ApiError, BackendDown, RunCancelled, streamRun } from '../api/client';
import type { Health, Run, Sample, SearchMatchLocation, SourceLocation, Stage } from '../api/types';
import type { WordRef } from '../components/PageOverlay';
import { ThemeToggle } from '../components/ThemeToggle';
import { ENGINES, engineLabel } from '../lib/engines';
import { findInRun, matchKeys, type Match } from '../lib/find';
import {
  clearDraft,
  createHistory,
  dirtyCount,
  hasUnsavedDrafts,
  pushHistory,
  redoHistory,
  undoHistory,
  type EditHistoryEntry,
  type HistoryStack,
} from '../lib/history';
import { lowest } from '../lib/lines';
import { checkFile, enqueue, isPdf, nextWaiting, settle, summary, type QueueItem } from '../lib/queue';
import { progress as reviewProgress, type WordAddr } from '../lib/review';
import { samples as siteSamples, site } from '../site';
import { FindBar } from './FindBar';
import { HistoryDrawer } from './HistoryDrawer';
import { InputPanel, type Input } from './InputPanel';
import { applyEvent, finishProgress, initialProgress, type Progress } from './progress';
import { QueueList } from './QueueList';
import { RunControl } from './RunControl';
import { toOptions, useStudioSettings } from './settings';
import { SettingsPanel } from './SettingsPanel';
import { ShortcutsDialog } from './ShortcutsDialog';
import { TabList } from './Tabs';
import { AnalyticsTab } from './tabs/AnalyticsTab';
import { CorrectionTab } from './tabs/CorrectionTab';
import { DetailsTab } from './tabs/DetailsTab';
import { EnginesTab } from './tabs/EnginesTab';
import { ExtractTab } from './tabs/ExtractTab';
import { MetricsTab } from './tabs/MetricsTab';
import { ReviewTab } from './tabs/ReviewTab';
import { TranscriptTab } from './tabs/TranscriptTab';
import { Viewer, type Overlays } from './Viewer';

type TabKey = 'transcript' | 'review' | 'engines' | 'correction' | 'metrics' | 'analytics' | 'extract' | 'details';
type HotFrom = 'viewer' | 'transcript' | 'lattice';

const DEFAULT_SAMPLE = 'sample_2_line';
const EMPTY_RESULT = 'No text lines were found. Try turning off illumination normalisation, switch binarisation to Otsu, or use a clearer photo.';

const FALLBACK_SAMPLES: Sample[] = siteSamples.map((s) => ({
  ...s,
  image_url: `/api/samples/${s.id}/image`,
  ground_truth: null,
}));

const typingIn = (t: EventTarget | null) =>
  t instanceof HTMLElement && (t.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(t.tagName));

function backendPort(): string {
  const target = (import.meta.env.VITE_API_TARGET as string | undefined) || 'http://127.0.0.1:8000';
  try {
    return new URL(target).port || '8000';
  } catch {
    return '8000';
  }
}

export default function Studio() {
  const match = useMatch('/studio/runs/:id');
  const runId = match?.params.id ?? null;
  const [params] = useSearchParams();
  const navigate = useNavigate();

  // backend
  const [health, setHealth] = useState<Health | null>(null);
  const [down, setDown] = useState(false);
  const [samples, setSamples] = useState<Sample[]>(FALLBACK_SAMPLES);

  // input and settings
  const { settings, update, adoptDefaults } = useStudioSettings();
  const [input, setInput] = useState<Input | null>(() => {
    const id = params.get('sample');
    return { kind: 'sample', id: id && siteSamples.some((s) => s.id === id) ? id : DEFAULT_SAMPLE };
  });
  const [groundTruth, setGroundTruth] = useState('');
  const [gtFromSample, setGtFromSample] = useState(false);

  // the run
  const [run, setRun] = useState<Run | null>(null);
  const [loadError, setLoadError] = useState<{ id: string; message: string } | null>(null);
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<Progress | null>(null);
  const [runError, setRunError] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);
  const activeRun = useRef<string | null>(null); // id from the stream's first event, for Stop (009)
  const [stopping, setStopping] = useState(false);

  // the batch queue (009): a ref mirrors the state so the running loop sees removals at once
  const [queue, setQueue] = useState<QueueItem[]>([]);
  const queueRef = useRef<QueueItem[]>([]);
  const stopAll = useRef(false);
  const [batch, setBatch] = useState<{ i: number; n: number; name: string } | null>(null);
  const updateQueue = useCallback((fn: (q: QueueItem[]) => QueueItem[]) => {
    queueRef.current = fn(queueRef.current);
    setQueue(queueRef.current);
  }, []);

  // view state
  const [pageIndex, setPageIndex] = useState(0);
  const [stage, setStage] = useState<Stage>('original');
  const [overlays, setOverlays] = useState<Overlays>({ lines: true, words: true, conf: true, enabled: true, heatmap: false });
  const [selectedLine, setSelectedLine] = useState<number | null>(null);
  const [selectedWord, setSelectedWord] = useState<WordRef | null>(null);
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [editHistory, setEditHistory] = useState<HistoryStack<EditHistoryEntry>>(() => createHistory(50));
  const editHistoryRef = useRef<HistoryStack<EditHistoryEntry>>(editHistory);
  const reviewChainRef = useRef<Map<string, Promise<unknown>>>(new Map());
  const [historyError, setHistoryError] = useState<{ runId: string; message: string } | null>(null);
  const pendingJumpRef = useRef<{ runId: string; page: number; lineId: number | null; wordIndex: number | null } | null>(null);
  const [hot, setHot] = useState<{ ref: WordRef; from: HotFrom } | null>(null);
  const [tab, setTab] = useState<TabKey>('transcript');
  const [historyOpen, setHistoryOpen] = useState(false);
  const [revealInViewer, setRevealInViewer] = useState(0);
  const [revealInPanel, setRevealInPanel] = useState(0);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);

  // proofreading (008): the word being checked; the viewer follows it
  const [reviewFocus, setReviewFocus] = useState<WordAddr | null>(null);
  const [focusToken, setFocusToken] = useState(0);

  // find in this run (010)
  const [findOpen, setFindOpen] = useState(false);
  const [findQ, setFindQ] = useState('');
  const [findIdx, setFindIdx] = useState(-1);
  const [findFocus, setFindFocus] = useState(0);

  const shown = run && run.id === runId ? run : null;
  const loadingRun = runId != null && !shown && loadError?.id !== runId;
  const page = shown?.pages[pageIndex] ?? null;

  const labels = useCallback((e: string) => health?.engines.find((x) => x.name === e)?.label ?? engineLabel(e), [health]);

  // ---------------------------------------------------------------- backend status
  useEffect(() => {
    let stop = false;
    let timer = 0;
    const tick = async () => {
      try {
        const h = await api.health();
        if (stop) return;
        setHealth(h);
        setDown(false);
        adoptDefaults(h.default_weights);
        timer = window.setTimeout(tick, h.engines.some((e) => e.state === 'loading') ? 2500 : 30_000);
      } catch {
        if (stop) return;
        setDown(true);
        timer = window.setTimeout(tick, 4000);
      }
    };
    void tick();
    return () => {
      stop = true;
      window.clearTimeout(timer);
    };
  }, [adoptDefaults]);

  // samples (and their transcripts) once the backend answers
  const healthy = health != null && !down;
  useEffect(() => {
    if (!healthy) return;
    let stop = false;
    api
      .samples()
      .then((list) => {
        if (stop || !list.length) return;
        setSamples(list);
        // fill in the preselected sample's ground truth
        setInput((cur) => {
          if (cur?.kind === 'sample') {
            const s = list.find((x) => x.id === cur.id);
            setGroundTruth((g) => (g ? g : s?.ground_truth ?? ''));
            setGtFromSample((f) => f || !!s?.ground_truth);
          }
          return cur;
        });
      })
      .catch(() => undefined);
    return () => {
      stop = true;
    };
  }, [healthy]);

  // ---------------------------------------------------------------- runs
  const runRef = useRef<Run | null>(null);
  useEffect(() => {
    runRef.current = run;
  }, [run]);

  const adopt = useCallback(
    (r: Run, fresh: boolean) => {
      setRun(r);
      if (fresh) {
        const pending = pendingJumpRef.current && pendingJumpRef.current.runId === r.id ? pendingJumpRef.current : null;
        if (pending) pendingJumpRef.current = null;
        const targetPage = pending && r.pages[pending.page] ? pending.page : 0;
        const pageLines = r.pages[targetPage]?.lines ?? [];
        const targetLineId =
          pending && pending.lineId != null && pageLines.some((l) => l.id === pending.lineId)
            ? pending.lineId
            : lowest(pageLines)?.id ?? null;
        setPageIndex(targetPage);
        setSelectedLine(targetLineId);
        setSelectedWord(
          pending && pending.lineId != null && targetLineId === pending.lineId && pending.wordIndex != null
            ? { line: targetLineId, word: pending.wordIndex }
            : null,
        );
        if (pending) {
          setFocusToken((n) => n + 1);
          setRevealInViewer((n) => n + 1);
          setRevealInPanel((n) => n + 1);
        }
        setDrafts({});
        const freshHistory = createHistory<EditHistoryEntry>(50);
        editHistoryRef.current = freshHistory;
        setEditHistory(freshHistory);
        setHistoryError(null);
        setHot(null);
        setReviewFocus(null);
        setFindIdx(-1);
        if (r.source.kind === 'sample' && r.source.sample_id) {
          setInput((cur) => (cur?.kind === 'file' ? cur : { kind: 'sample', id: r.source.sample_id! }));
        }
      }
    },
    [],
  );

  // open /studio/runs/:id
  useEffect(() => {
    if (!runId || (run && run.id === runId)) return;
    const ac = new AbortController();
    api
      .run(runId, ac.signal)
      .then((r) => {
        if (ac.signal.aborted || r.id !== runId) return;
        setLoadError(null);
        adopt(r, true);
      })
      .catch((ex) => {
        if (ex instanceof DOMException && ex.name === 'AbortError') return;
        if (ex instanceof BackendDown) setDown(true);
        if (pendingJumpRef.current?.runId === runId) pendingJumpRef.current = null;
        setLoadError({ id: runId, message: ex instanceof Error ? ex.message : String(ex) });
      });
    return () => ac.abort();
  }, [runId, run, adopt]);

  useEffect(() => {
    document.title = shown ? `${shown.source.name} · Studio · ${site.shortTitle}` : `Studio · ${site.shortTitle}`;
  }, [shown]);

  /** One run through the stream. Remembers the run id so Stop can cancel it on the server. */
  const runOne = async (inp: Input, gt: string): Promise<Run> => {
    const options = toOptions(settings);
    setProgress(initialProgress(options.engines));
    const ac = new AbortController();
    abort.current = ac;
    try {
      const r = await streamRun(
        {
          file: inp.kind === 'file' ? inp.file : undefined,
          sampleId: inp.kind === 'sample' ? inp.id : undefined,
          options,
          groundTruth: gt,
        },
        (ev) => {
          if (ev.type === 'accepted') activeRun.current = ev.run_id;
          setProgress((p) => (p ? applyEvent(p, ev) : p));
        },
        ac.signal,
      );
      setProgress((p) => (p ? finishProgress(p, r.engines_used) : p));
      return r;
    } finally {
      abort.current = null;
      activeRun.current = null;
    }
  };

  const failure = (ex: unknown): string => {
    if (ex instanceof RunCancelled) return 'Stopped. The server dropped the run; nothing was saved.';
    if (ex instanceof DOMException && ex.name === 'AbortError')
      return 'Stopped waiting. The backend may still finish this run; it will then appear in History.';
    if (ex instanceof BackendDown) {
      setDown(true);
      return `Can't reach the backend on :${backendPort()}.`;
    }
    return ex instanceof ApiError || ex instanceof Error ? ex.message : String(ex);
  };

  const showFile = (file: File) =>
    setInput((cur) => {
      if (cur?.kind === 'file' && cur.file === file) return cur;
      if (cur?.kind === 'file' && cur.url) URL.revokeObjectURL(cur.url);
      return { kind: 'file', file, url: isPdf(file) ? null : URL.createObjectURL(file) };
    });

  /** Read every waiting file in turn; Stop leaves the rest waiting (Resume carries on). */
  const runQueue = async () => {
    setRunning(true);
    setRunError(null);
    stopAll.current = false;
    let last: Run | null = null;
    const failed: string[] = [];
    for (;;) {
      if (stopAll.current) break;
      const item = nextWaiting(queueRef.current);
      if (!item) break;
      updateQueue((q) => settle(q, item.id, { state: 'running' }));
      const n = queueRef.current.length;
      setBatch({ i: queueRef.current.findIndex((x) => x.id === item.id) + 1, n, name: item.file.name });
      showFile(item.file);
      if (runId) navigate('/studio');
      try {
        const r = await runOne({ kind: 'file', file: item.file, url: null }, '');
        updateQueue((q) => settle(q, item.id, { state: 'done', runId: r.id }));
        last = r;
      } catch (ex) {
        const stopped = ex instanceof RunCancelled || (ex instanceof DOMException && ex.name === 'AbortError');
        if (stopped || ex instanceof BackendDown) {
          updateQueue((q) => settle(q, item.id, { state: 'waiting' })); // read it again on Resume
          setRunError(stopped ? 'Stopped. The files left are waiting; press Resume to carry on.' : failure(ex));
          break;
        }
        const msg = failure(ex);
        failed.push(item.file.name);
        updateQueue((q) => settle(q, item.id, { state: 'failed', error: msg }));
      }
    }
    setRunning(false);
    setStopping(false);
    setBatch(null);
    if (failed.length && !stopAll.current) setRunError(`${failed.length} of the files failed: ${failed.join(', ')}. Hover a file for the reason.`);
    if (last) {
      adopt(last, true);
      setTab('transcript');
      navigate(`/studio/runs/${last.id}`);
    }
  };

  const digitize = async () => {
    if (nextWaiting(queueRef.current)) return runQueue();
    if (!input) return;
    setRunning(true);
    setRunError(null);
    setStopping(false);
    try {
      const r = await runOne(input, groundTruth);
      adopt(r, true);
      setTab('transcript');
      navigate(`/studio/runs/${r.id}`);
    } catch (ex) {
      setRunError(failure(ex));
    } finally {
      setRunning(false);
      setStopping(false);
    }
  };

  /** Stop: cancel the run on the server (009); if there is no id yet, just stop waiting. */
  const stop = async () => {
    stopAll.current = true;
    const id = activeRun.current;
    if (!id) {
      abort.current?.abort();
      return;
    }
    setStopping(true);
    try {
      await api.cancelRun(id);
    } catch {
      abort.current?.abort(); // already finished, or the backend went away
    }
  };

  // ---------------------------------------------------------------- input
  const pickSample = (id: string) => {
    if (input?.kind === 'file' && input.url) URL.revokeObjectURL(input.url);
    setInput({ kind: 'sample', id });
    updateQueue((q) => q.filter((x) => x.state === 'running'));
    const s = samples.find((x) => x.id === id);
    if (gtFromSample || !groundTruth.trim()) {
      setGroundTruth(s?.ground_truth ?? '');
      setGtFromSample(!!s?.ground_truth);
    }
    setRunError(null);
    setProgress(null);
    navigate(`/studio?sample=${id}`, { replace: !runId });
  };

  const pickFile = (file: File) => {
    if (input?.kind === 'file' && input.url) URL.revokeObjectURL(input.url);
    const isPdf = file.type === 'application/pdf' || /\.pdf$/i.test(file.name);
    setInput({ kind: 'file', file, url: isPdf ? null : URL.createObjectURL(file) });
    if (gtFromSample) {
      setGroundTruth('');
      setGtFromSample(false);
    }
    setRunError(null);
    setProgress(null);
    if (runId) navigate('/studio');
    else if (params.get('sample')) navigate('/studio', { replace: true });
  };

  const clearInput = () => {
    if (input?.kind === 'file' && input.url) URL.revokeObjectURL(input.url);
    setInput(null);
  };

  /** Files from the drop zone, the file picker or the camera. One file is the old single-file flow;
   *  more (or more while a queue exists) go to the batch queue. */
  const onFiles = (files: File[]) => {
    const limits = { maxMb: health?.limits.max_upload_mb ?? 25, maxPages: health?.limits.max_pdf_pages ?? 10 };
    if (files.length === 1 && !queueRef.current.length) {
      const why = checkFile(files[0], limits);
      if (why) return [{ name: files[0].name, reason: why }];
      pickFile(files[0]);
      return [];
    }
    const seed = !queueRef.current.length && input?.kind === 'file' ? [input.file] : [];
    if (gtFromSample) {
      // a batch has no ground truth; don't leave a sample's transcript in the field
      setGroundTruth('');
      setGtFromSample(false);
    }
    const { items, rejected } = enqueue(queueRef.current, [...seed, ...files], limits);
    updateQueue(() => items);
    const first = nextWaiting(items);
    if (first && !running) {
      showFile(first.file);
      setRunError(null);
      setProgress(null);
      if (runId) navigate('/studio');
    }
    return rejected.filter((r) => !seed.some((f) => f.name === r.name));
  };

  // ---------------------------------------------------------------- disabled reasons
  const enabled = ENGINES.filter((e) => settings.enabled[e]);
  const usable = enabled.filter((e) => health?.engines.find((x) => x.name === e)?.state !== 'unavailable');
  let disabledReason: string | null = null;
  if (down) disabledReason = `The backend isn't reachable on :${backendPort()}.`;
  else if (!health) disabledReason = 'Checking the backend…';
  else if (!input && !nextWaiting(queue)) disabledReason = 'Choose a sample, drop a file or use the camera.';
  else if (!enabled.length) disabledReason = 'Turn on at least one engine.';
  else if (!usable.length)
    disabledReason = `No engine is ready: ${enabled
      .map((e) => `${labels(e)}: ${health.engines.find((x) => x.name === e)?.error ?? 'unavailable'}`)
      .join('; ')}`;
  else if (usable.every((e) => (settings.weights[e] ?? 0) === 0)) disabledReason = 'Give at least one engine a weight above 0.';
  const loadingEngines = health?.engines.filter((e) => e.state === 'loading' && settings.enabled[e.name]) ?? [];
  const qs = summary(queue);
  const runLabel = qs.waiting
    ? qs.done + qs.failed > 0 || runError
      ? `Resume (${qs.waiting} left)`
      : `Digitize ${qs.waiting} ${qs.waiting === 1 ? 'file' : 'files'}`
    : undefined;

  // ---------------------------------------------------------------- selection sync & editing history
  const selectFromViewer = (id: number) => {
    setSelectedLine(id);
    setRevealInPanel((n) => n + 1);
  };
  const selectWordFromViewer = (ref: WordRef) => {
    setSelectedLine(ref.line);
    setSelectedWord(ref);
    setRevealInPanel((n) => n + 1);
  };
  const selectFromPanel = (id: number) => {
    setSelectedLine(id);
    setRevealInViewer((n) => n + 1);
  };
  const selectWordFromPanel = (ref: WordRef | null) => {
    setSelectedWord(ref);
    if (ref) {
      setSelectedLine(ref.line);
      setFocusToken((n) => n + 1);
    }
  };
  const hotFrom = (from: HotFrom) => (ref: WordRef | null) => setHot(ref ? { ref, from } : null);
  const changePage = (i: number) => {
    setPageIndex(i);
    setSelectedLine(lowest(shown?.pages[i]?.lines ?? [])?.id ?? null);
    setSelectedWord(null);
    setHot(null);
  };

  const handleDraftChange = useCallback((key: string, text: string | null) => {
    setDrafts((cur) => (text == null ? clearDraft(cur, key) : cur[key] === text ? cur : { ...cur, [key]: text }));
  }, []);

  const queueReview = useCallback(<T,>(targetRunId: string, fn: () => Promise<T>): Promise<T> => {
    const prev = reviewChainRef.current.get(targetRunId) ?? Promise.resolve();
    const next = prev.then(fn, fn);
    const settled = next.then(
      () => undefined,
      () => undefined,
    );
    reviewChainRef.current.set(targetRunId, settled);
    void settled.finally(() => {
      if (reviewChainRef.current.get(targetRunId) === settled) {
        reviewChainRef.current.delete(targetRunId);
      }
    });
    return next;
  }, []);

  const handlePushHistory = useCallback((entry: EditHistoryEntry) => {
    const next = pushHistory(editHistoryRef.current, entry);
    editHistoryRef.current = next;
    setEditHistory(next);
    setHistoryError(null);
  }, []);

  const handleUndo = useCallback(async () => {
    const active = runRef.current;
    if (!active) return;
    const targetRunId = active.id;
    await queueReview(targetRunId, async () => {
      if (runRef.current?.id !== targetRunId) return;
      const prevStack = editHistoryRef.current;
      const { stack, item } = undoHistory(prevStack);
      if (!item) return;
      editHistoryRef.current = stack;
      setEditHistory(stack);
      setHistoryError((prev) => (prev?.runId === targetRunId ? null : prev));
      try {
        const updated = await api.review(targetRunId, [item.inverse]);
        if (runRef.current?.id === targetRunId) adopt(updated, false);
      } catch (ex) {
        if (runRef.current?.id === targetRunId) {
          if (editHistoryRef.current === stack) {
            editHistoryRef.current = prevStack;
            setEditHistory(prevStack);
          }
          setHistoryError({
            runId: targetRunId,
            message: `Couldn't undo “${item.label}”: ${ex instanceof ApiError || ex instanceof Error ? ex.message : String(ex)}`,
          });
        }
      }
    });
  }, [queueReview, adopt]);

  const handleRedo = useCallback(async () => {
    const active = runRef.current;
    if (!active) return;
    const targetRunId = active.id;
    await queueReview(targetRunId, async () => {
      if (runRef.current?.id !== targetRunId) return;
      const prevStack = editHistoryRef.current;
      const { stack, item } = redoHistory(prevStack);
      if (!item) return;
      editHistoryRef.current = stack;
      setEditHistory(stack);
      setHistoryError((prev) => (prev?.runId === targetRunId ? null : prev));
      try {
        const updated = await api.review(targetRunId, [item.op]);
        if (runRef.current?.id === targetRunId) adopt(updated, false);
      } catch (ex) {
        if (runRef.current?.id === targetRunId) {
          if (editHistoryRef.current === stack) {
            editHistoryRef.current = prevStack;
            setEditHistory(prevStack);
          }
          setHistoryError({
            runId: targetRunId,
            message: `Couldn't redo “${item.label}”: ${ex instanceof ApiError || ex instanceof Error ? ex.message : String(ex)}`,
          });
        }
      }
    });
  }, [queueReview, adopt]);

  const confirmLeaveDirty = useCallback(
    () => !hasUnsavedDrafts(drafts) || window.confirm(`You have ${dirtyCount(drafts)} unsaved draft edit(s). Switch runs and discard them?`),
    [drafts],
  );

  const jumpToSourceLocation = useCallback(
    (loc: SourceLocation) => {
      if (!shown || !shown.pages[loc.page]) return;
      setPageIndex(loc.page);
      if (loc.line_id != null) {
        setSelectedLine(loc.line_id);
        const wi = loc.word_indices.length ? loc.word_indices[0] : null;
        setSelectedWord(wi != null ? { line: loc.line_id, word: wi } : null);
      } else {
        setSelectedLine(null);
        setSelectedWord(null);
      }
      setHot(null);
      setFocusToken((n) => n + 1);
      setRevealInViewer((n) => n + 1);
      setRevealInPanel((n) => n + 1);
    },
    [shown],
  );

  const openSearchLocation = useCallback(
    (targetRunId: string, loc: SearchMatchLocation): boolean => {
      if (shown && shown.id === targetRunId) {
        const targetPage = shown.pages[loc.page] ? loc.page : 0;
        const pageLines = shown.pages[targetPage]?.lines ?? [];
        const targetLineId =
          loc.line_id != null && pageLines.some((l) => l.id === loc.line_id)
            ? loc.line_id
            : lowest(pageLines)?.id ?? null;
        setPageIndex(targetPage);
        setSelectedLine(targetLineId);
        setSelectedWord(
          loc.line_id != null && targetLineId === loc.line_id && loc.word_index != null
            ? { line: targetLineId, word: loc.word_index }
            : null,
        );
        setHot(null);
        setFocusToken((n) => n + 1);
        setRevealInViewer((n) => n + 1);
        setRevealInPanel((n) => n + 1);
        setTab('transcript');
        return true;
      }
      if (!confirmLeaveDirty()) return false;
      pendingJumpRef.current = {
        runId: targetRunId,
        page: loc.page,
        lineId: loc.line_id,
        wordIndex: loc.word_index,
      };
      setTab('transcript');
      navigate(`/studio/runs/${targetRunId}`);
      return true;
    },
    [shown, confirmLeaveDirty, navigate],
  );

  // ---------------------------------------------------------------- proofreading (008)
  const focusWord = useCallback((a: WordAddr | null) => {
    setReviewFocus(a);
    if (!a) return;
    setPageIndex(a.page);
    setSelectedLine(a.line);
    setHot(null);
    setFocusToken((n) => n + 1);
    setRevealInPanel((n) => n + 1);
  }, []);
  const reviewed = useMemo(() => new Set(Object.keys(shown?.review?.decisions ?? {})), [shown]);

  // ---------------------------------------------------------------- find (010)
  const matches = useMemo<Match[]>(() => (shown && findOpen ? findInRun(shown, findQ) : []), [shown, findOpen, findQ]);
  const goMatch = useCallback((list: Match[], i: number) => {
    const m = list[i];
    if (!m) return;
    setFindIdx(i);
    setPageIndex(m.page);
    setSelectedLine(m.line);
    setHot(null);
    setFocusToken((n) => n + 1);
    setRevealInPanel((n) => n + 1);
  }, []);
  const onFindQuery = (q: string) => {
    setFindQ(q);
    const list = shown ? findInRun(shown, q) : [];
    if (list.length) {
      // the first match at or after the page being read
      const at = list.findIndex((m) => m.page >= pageIndex);
      goMatch(list, at < 0 ? 0 : at);
    } else setFindIdx(-1);
  };
  const stepMatch = (dir: 1 | -1) => {
    if (!matches.length) return;
    goMatch(matches, ((findIdx < 0 ? (dir === 1 ? -1 : 0) : findIdx) + dir + matches.length) % matches.length);
  };
  const closeFind = () => {
    setFindOpen(false);
    setFindIdx(-1);
  };
  const pageMatches = useMemo(() => matchKeys(matches, pageIndex), [matches, pageIndex]);
  const currentMatch = useMemo(
    () => (findIdx >= 0 && matches[findIdx] ? matchKeys([matches[findIdx]], pageIndex) : new Set<string>()),
    [matches, findIdx, pageIndex],
  );

  // "/" or Ctrl/Cmd+Shift+F opens find; "?" lists the shortcuts; Ctrl/Cmd+Z/Y undo/redo
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (typingIn(e.target) || historyOpen || shortcutsOpen) return;
      if (e.target instanceof HTMLElement && e.target.closest('dialog')) return;
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
        if (!shown) return;
        e.preventDefault();
        if (e.shiftKey) void handleRedo();
        else void handleUndo();
        return;
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'y' && !e.shiftKey) {
        if (!shown) return;
        e.preventDefault();
        void handleRedo();
        return;
      }
      const findKey = (e.key === '/' && !e.metaKey && !e.ctrlKey) || ((e.metaKey || e.ctrlKey) && e.shiftKey && e.key.toLowerCase() === 'f');
      if (findKey && shown) {
        e.preventDefault();
        setFindOpen(true);
        setFindFocus((n) => n + 1);
      } else if (e.key === '?' && !e.metaKey && !e.ctrlKey) {
        e.preventDefault();
        setShortcutsOpen(true);
      }
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [shown, historyOpen, shortcutsOpen, handleUndo, handleRedo]);

  const viewerFocus =
    tab === 'review' && reviewFocus && reviewFocus.page === pageIndex
      ? { line: reviewFocus.line, word: reviewFocus.word }
      : findOpen && findIdx >= 0 && matches[findIdx]?.page === pageIndex
        ? { line: matches[findIdx].line, word: matches[findIdx].word }
        : selectedWord && (tab === 'transcript' || tab === 'extract')
          ? selectedWord
          : null;

  const preview = useMemo(() => {
    if (!input) return { src: null, label: '' };
    if (input.kind === 'sample') {
      const s = samples.find((x) => x.id === input.id);
      return { src: s?.image_url ?? `/api/samples/${input.id}/image`, label: s?.title ?? input.id };
    }
    return { src: input.url, label: input.file.name };
  }, [input, samples]);

  const rp = shown ? reviewProgress(shown) : null;
  const tabs = [
    { key: 'transcript' as const, label: 'Transcript' },
    {
      key: 'review' as const,
      label: 'Review',
      badge:
        rp && rp.flagged > 0 ? (
          <span className={`tab-count num${rp.checked === rp.flagged ? ' done' : ''}`} aria-label={`(${rp.checked} of ${rp.flagged} checked)`}>
            {rp.checked}/{rp.flagged}
          </span>
        ) : undefined,
    },
    { key: 'engines' as const, label: 'Engines' },
    {
      key: 'correction' as const,
      label: 'Correction',
      badge: shown?.correction ? <span className="tab-badge" aria-label="(has a correction)" /> : undefined,
    },
    { key: 'metrics' as const, label: 'Metrics' },
    { key: 'analytics' as const, label: 'Analytics' },
    { key: 'extract' as const, label: 'Extract' },
    { key: 'details' as const, label: 'Details' },
  ];

  const empty = shown != null && shown.summary.lines === 0;

  return (
    <div className="studio">
      <a href="#studio-main" className="skip-link">
        Skip to the document
      </a>
      <header className="studio-bar">
        <Link to="/" className="brand">
          {site.shortTitle}
        </Link>
        <span className="bar-sep" aria-hidden>
          /
        </span>
        <h1 className="bar-title">Studio</h1>
        {shown && (
          <span className="bar-run" title={shown.source.name}>
            {shown.source.name}
          </span>
        )}
        <div className="bar-actions">
          <button type="button" className="btn btn-quiet" onClick={() => setHistoryOpen(true)} disabled={down} aria-label="History">
            <History aria-hidden /> <span className="hide-sm">History</span>
          </button>
          <button type="button" className="icon-btn hide-sm" onClick={() => setShortcutsOpen(true)} aria-label="Keyboard shortcuts (?)" title="Keyboard shortcuts (?)">
            <Keyboard aria-hidden />
          </button>
          <Link to="/" className="btn btn-quiet hide-sm">
            Project page
          </Link>
          <ThemeToggle />
        </div>
      </header>

      {down && (
        <div className="banner" role="alert">
          <TriangleAlert aria-hidden />
          <p>
            Can't reach the backend on :{backendPort()}. Start it with <code>make api</code>.
          </p>
        </div>
      )}

      {historyError && historyError.runId === shown?.id && (
        <div className="banner" role="alert">
          <CircleAlert aria-hidden />
          <p>{historyError.message}</p>
          <button
            type="button"
            className="icon-btn"
            aria-label="Dismiss error"
            onClick={() => setHistoryError(null)}
          >
            <X aria-hidden />
          </button>
        </div>
      )}

      <div className="studio-grid">
        <aside className="panel panel-left" aria-label="Input and pipeline settings">
          <InputPanel
            samples={samples}
            input={input}
            limits={health?.limits ?? null}
            onSample={pickSample}
            onFiles={onFiles}
            onClear={clearInput}
            disabled={running}
            queue={
              queue.length > 0 ? (
                <QueueList
                  items={queue}
                  running={running}
                  onRemove={(id) => updateQueue((q) => q.filter((x) => x.id !== id || x.state !== 'waiting'))}
                  onClearFinished={() => updateQueue((q) => q.filter((x) => x.state === 'waiting' || x.state === 'running'))}
                />
              ) : undefined
            }
          />
          <SettingsPanel
            settings={settings}
            update={update}
            health={health}
            groundTruth={groundTruth}
            onGroundTruth={(v) => {
              setGroundTruth(v);
              setGtFromSample(false);
            }}
            gtFromSample={gtFromSample}
            disabled={running}
          />
          <RunControl
            running={running}
            progress={progress}
            error={runError}
            disabledReason={disabledReason}
            onRun={digitize}
            onCancel={() => void stop()}
            labels={labels}
            runLabel={runLabel}
            stopping={stopping}
            batchNote={batch ? `File ${batch.i} of ${batch.n}: ${batch.name}` : null}
          />
          {!running && !disabledReason && loadingEngines.length > 0 && (
            <p className="hint loading-note">
              {loadingEngines.map((e) => e.label).join(', ')} {loadingEngines.length === 1 ? 'is' : 'are'} still loading; the run
              will wait for {loadingEngines.length === 1 ? 'it' : 'them'}.
            </p>
          )}
        </aside>

        <main
          id="studio-main"
          className="panel panel-center"
          aria-label="Document viewer"
          style={page && page.width > 0 ? ({ '--doc-aspect': (page.height / page.width).toFixed(3) } as React.CSSProperties) : undefined}
        >
          <Viewer
            page={page}
            previewSrc={shown ? null : runId ? null : preview.src}
            previewLabel={shown ? shown.source.name : preview.label}
            pageCount={shown?.pages.length ?? 0}
            pageIndex={pageIndex}
            onPage={changePage}
            stage={stage}
            onStage={setStage}
            overlays={overlays}
            onOverlays={setOverlays}
            selectedLine={selectedLine}
            onSelectLine={selectFromViewer}
            onWordClick={selectWordFromViewer}
            hot={hot?.ref ?? null}
            hotFromViewer={hot?.from === 'viewer'}
            onHot={hotFrom('viewer')}
            engines={shown?.engines_used ?? []}
            labels={labels}
            revealToken={revealInViewer}
            focus={viewerFocus}
            focusToken={focusToken}
            reviewed={reviewed}
            matches={pageMatches}
            current={currentMatch}
          >
            {!shown && !runId && input?.kind === 'file' && !input.url && (
              <div className="viewer-note">
                <p>
                  <strong>{input.file.name}</strong>
                </p>
                <p className="hint">
                  PDF pages are rendered by the backend; the first {health?.limits.max_pdf_pages ?? 10} are read. Digitize to see
                  them.
                </p>
              </div>
            )}
            {loadingRun && (
              <div className="viewer-note">
                <LoaderCircle className="spin" aria-hidden /> Opening run {runId}…
              </div>
            )}
            {empty && (
              <div className="viewer-note viewer-note-bottom" role="status">
                <CircleAlert aria-hidden /> {EMPTY_RESULT}
              </div>
            )}
          </Viewer>
        </main>

        <section className="panel panel-right" aria-label="Results">
          {shown ? (
            <>
              <div className="panel-right-head">
                <div className="tabbar">
                  <TabList tabs={tabs} active={tab} onChange={setTab} idPrefix="res" label="Results" />
                </div>
                {findOpen && (
                  <FindBar
                    query={findQ}
                    onQuery={onFindQuery}
                    count={matches.length}
                    index={findIdx}
                    onStep={stepMatch}
                    onClose={closeFind}
                    focusToken={findFocus}
                  />
                )}
              </div>
              <div
                role="tabpanel"
                id={`res-panel-${tab}`}
                aria-labelledby={`res-tab-${tab}`}
                className="tabpanel"
                tabIndex={0}
              >
                {empty && tab !== 'details' ? (
                  <div className="notice warn">
                    <CircleAlert aria-hidden />
                    <p>{EMPTY_RESULT}</p>
                  </div>
                ) : (
                  <>
                    {tab === 'transcript' && (
                      <TranscriptTab
                        run={shown}
                        pageIndex={pageIndex}
                        selectedLine={selectedLine}
                        onSelectLine={selectFromPanel}
                        hot={hot?.ref ?? null}
                        hotFromHere={hot?.from === 'transcript'}
                        onHot={hotFrom('transcript')}
                        engines={shown.engines_used}
                        labels={labels}
                        revealToken={revealInPanel}
                        reviewed={reviewed}
                        matches={pageMatches}
                        current={currentMatch}
                        onFind={
                          findOpen
                            ? undefined
                            : () => {
                                setFindOpen(true);
                                setFindFocus((n) => n + 1);
                              }
                        }
                        selectedWord={selectedWord}
                        onSelectWord={selectWordFromPanel}
                        onRun={(r) => adopt(r, false)}
                        stage={stage}
                        drafts={drafts}
                        onDraftChange={handleDraftChange}
                        history={editHistory}
                        onPushHistory={handlePushHistory}
                        onUndo={() => void handleUndo()}
                        onRedo={() => void handleRedo()}
                        onQueueReview={queueReview}
                      />
                    )}
                    {tab === 'review' && (
                      <ReviewTab
                        run={shown}
                        stage={stage}
                        onRun={(r) => adopt(r, false)}
                        focus={reviewFocus}
                        onFocus={focusWord}
                        labels={labels}
                        drafts={drafts}
                        onDraftChange={handleDraftChange}
                        onPushHistory={handlePushHistory}
                        onQueueReview={queueReview}
                      />
                    )}
                    {tab === 'engines' && (
                      <EnginesTab
                        run={shown}
                        pageIndex={pageIndex}
                        selectedLine={selectedLine}
                        onSelectLine={selectFromPanel}
                        hot={hot?.ref ?? null}
                        onHot={hotFrom('lattice')}
                        labels={labels}
                        revealToken={revealInPanel}
                      />
                    )}
                    {tab === 'correction' && (
                      <CorrectionTab run={shown} health={health} pageIndex={pageIndex} onRun={(r) => adopt(r, false)} />
                    )}
                    {tab === 'metrics' && <MetricsTab run={shown} onRun={(r) => adopt(r, false)} labels={labels} />}
                    {tab === 'analytics' && <AnalyticsTab run={shown} labels={labels} />}
                    {tab === 'extract' && (
                      <ExtractTab run={shown} onRun={(r) => adopt(r, false)} onJumpLocation={jumpToSourceLocation} />
                    )}
                    {tab === 'details' && <DetailsTab run={shown} health={health} pageIndex={pageIndex} labels={labels} />}
                  </>
                )}
              </div>
            </>
          ) : loadError && loadError.id === runId ? (
            <div className="panel-empty">
              <div className="notice error" role="alert">
                <CircleAlert aria-hidden />
                <div>
                  <p>
                    Couldn't open run <code>{runId}</code>: {loadError.message}
                  </p>
                  <p>
                    <Link to="/studio">Start a new run</Link> or open one from History.
                  </p>
                </div>
              </div>
            </div>
          ) : (
            <div className="panel-empty">
              <h2 className="panel-title">Results</h2>
              <p>
                {loadingRun
                  ? 'Opening the run…'
                  : running
                    ? `Reading ${batch ? `file ${batch.i} of ${batch.n}` : 'the document'}. The results open here when ${batch ? 'the queue' : 'it'} finishes.`
                    : 'Digitize the document to see the transcript, how each engine read every word, the vote, and the error rates.'}
              </p>
              <ol className="empty-steps">
                <li>Pick a sample, drop a file or use the camera.</li>
                <li>Adjust preprocessing and the engines if you like.</li>
                <li>Press Digitize. Progress streams in as each stage finishes.</li>
              </ol>
            </div>
          )}
        </section>
      </div>

      <ShortcutsDialog open={shortcutsOpen} onClose={() => setShortcutsOpen(false)} />

      <HistoryDrawer
        open={historyOpen}
        onClose={() => setHistoryOpen(false)}
        currentId={shown?.id ?? null}
        onOpenRun={(id) => {
          if (id === shown?.id) {
            pendingJumpRef.current = null;
            return true;
          }
          if (!confirmLeaveDirty()) return false;
          pendingJumpRef.current = null;
          navigate(`/studio/runs/${id}`);
          return true;
        }}
        onOpenLocation={openSearchLocation}
        onDeleted={(id) => {
          if (id === runId) navigate('/studio');
        }}
      />
    </div>
  );
}
