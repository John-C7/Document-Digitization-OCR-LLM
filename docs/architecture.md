# System & Application Architecture

This document maps the end-to-end runtime architecture of **docdigitize** — from the React 19 academic project page and proofreading Studio to FastAPI orchestration, the multi-stage OCR pipeline, the 4-tier local SQLite cache, and CPU concurrency budgeting.

See also: [docs/models.md](models.md) for layer-by-layer neural network and decoder diagrams (`MaskedConformerHTR`, `PP-OCRv6_small_det`, `router.py`).

---

## 1. End-to-End Application & System Architecture

```mermaid
flowchart TD
    subgraph Client["Frontend (client/ - React 19 + TypeScript + Vite 7)"]
        Landing["Project Page ('/')\nTeaser, Method (Figs 2-3), Results"]
        Studio["Studio ('/studio')\nViewer, Inspector, Review, Analytics,\nExtract, Compare, Batch Queue"]
        API_Client["Typed API Client\nclient/src/api/client.ts + types.ts"]
        Landing --> API_Client
        Studio --> API_Client
    end

    subgraph Server["Backend (backend/docdigitize/ - FastAPI)"]
        Routes["HTTP + NDJSON Stream API\napi.py"]
        Sec["Upload Security & Secret Redaction\nsecurity.py (magic bytes, bomb guard)"]
        Jobs["Job Registry & Cooperative Cancel\njobs.py"]
        Batch["Persistent Batch Queue\nbatch.py (SHA-256 dedup, resume)"]
        Runs["Run Persistence Store\nruns.py (backend/.runs/)"]
        Routes --> Sec
        Routes --> Jobs
        Routes --> Batch
        Routes --> Runs
    end

    subgraph Exec["OCR Execution Engine"]
        ParPages["Multi-Page Orchestrator\nparallel_pages.py (RAM-guarded 2x2)"]
        Pipe["Per-Page Pipeline\npipeline.py"]
        Cache["4-Tier Local SQLite WAL Cache\ncache.py (ocr_cache.db)"]
        ParPages --> Pipe
        Pipe <--> Cache
    end

    subgraph Post["Human-in-the-Loop & Downstream"]
        Review["Single Canonical Final Text\nreview.py (Decision > Correction > Consensus)"]
        Extract["Structured Extraction\nextract.py (ReDoS-guarded templates)"]
        Search["Collection Search Index\nsearch_index.py (lexical + TF-IDF hybrid)"]
        Export["Exporters (export.py)\nTXT, MD, JSON, CSV, ALTO, PAGE XML,\nDigitized & Searchable PDF"]
        Review --> Extract
        Review --> Search
        Review --> Export
    end

    API_Client <-->|"HTTP / NDJSON SSE"| Routes
    Sec --> ParPages
    ParPages --> Runs
    Runs --> Review
```

> **Canonical text invariant (ADR-0005):** Every downstream reader (exports, evaluation scoring, search indexing, extraction, and the Studio Final view) reads exclusively through `review.final_lines` / `review.final_text` / `run["final"]`.

---

## 2. Per-Page OCR Pipeline, Routing & Post-Processing Flow

```mermaid
flowchart TD
    In["Upload Image or PDF\n(pypdfium2 at 200 DPI, EXIF upright)"] --> Pre["Adaptive Preprocessing (imaging.py)\nQuality report, perspective warp,\nalias-free 3-stage ±28° deskew,\n500px illumination norm, bilateral denoise,\nCLAHE, float32 Sauvola/Otsu"]

    Pre --> Views["4 Canonical Views\ncolor | normalized | enhanced | binary"]

    Views --> DetGate{"Single-line strip?\n(line-mode HTR active)"}
    DetGate -->|"Yes"| FastLine["single_line_fastpath\n(0 ms detector bypass)"]
    DetGate -->|"No"| OnnxDet["Cached ONNX PP-OCRv6_small_det\nonnx_det.py (allow_spinning=0,\nsingle-pass norm, long side <= 2048px)"]
    OnnxDet --> EdgeFilter["3-Condition reject_edge_marks()\n(border + h < 0.35*med + ink < 3%)"]
    EdgeFilter --> GroupLines["Line Grouping\nlayout.py (group_lines)"]
    GroupLines --> Sobel["Zone-Sliced Sobel Rescue\n(skip blank zones, < 30% coverage)"]
    Sobel --> DetFallback{"Valid lines?"}
    DetFallback -->|"No"| FallbackChain["Fallback Chain\nProjection -> HTR word det -> PaddlePaddle"]
    DetFallback -->|"Yes"| StructTables
    FallbackChain --> StructTables
    FastLine --> StructTables

    StructTables["Layout & Table Analysis\nstructure.py (multi-column order)\ntables.py (row-voting borderless gutters)"] --> Route["Visual Line Router (router.py)\n5 features at H=48 -> frozen logistic reg\n+ neighborhood smoothing"]

    Route -->|"p_printed >= 0.98"| R_Print["printed_only\nPP-OCRv6 only"]
    Route -->|"p_hw >= 0.90"| R_HW["htr_first\nHTR v4.1 -> accept if confident"]
    Route -->|"ambiguous / fallback"| R_Ens["ensemble\nConcurrent readers on shared crops"]

    R_HW -->|"low conf / narrow margin"| R_Ens
    R_Ens --> Readers["Shared-Crop Readers (engines/)\nHTR v4.1 (ONNX INT8, LPT parallel,\nfast pruned beam-20 + near-tie lexicon)\nPP-OCRv6 | Tesseract 5 | EasyOCR"]

    R_Print --> Rover
    R_HW -->|"accepted"| Rover
    Readers --> Rover

    Rover["ROVER Consensus & Risk (rover.py)\nLevenshtein slot alignment, null votes,\nlexicon bonus, calibrated conf, risk_score"] --> PostOpt{"Optional Post-Processing"}

    PostOpt -->|"dictionary_postprocess"| DictPost["SymSpell + Visual Confusion\nlexicon_post.py (protected tokens)"]
    PostOpt -->|"coherence_rescore"| CohPost["Local N-gram Coherence\ncoherence.py"]
    PostOpt -->|"user trigger"| LLM["Constrained LLM / Selective VLM\ncorrect.py, vlm.py\n(audit trail, local-only/consent guards)"]
    PostOpt -->|"off"| ReviewOut["Studio Review & Canonical Final Text\nreview.py"]

    DictPost --> ReviewOut
    CohPost --> ReviewOut
    LLM --> ReviewOut
```

---

## 3. 4-Tier Local SQLite WAL Cache & Writer Adaptation

```mermaid
sequenceDiagram
    participant Pipe as pipeline.py
    participant T1 as Tier 1 (Exact SHA-256)
    participant T2 as Tier 2 (Static Boilerplate)
    participant T3 as Tier 3 (Exact Decisions)
    participant T4 as Tier 4 (WriterProfile)
    participant DB as SQLite WAL (ocr_cache.db)

    Note over Pipe,DB: Local-only persistence; secret-bearing keys are rejected before write.
    Pipe->>T1: Lookup detection & per-engine hypothesis key (READ_VERSION=3)
    alt Tier 1 hit
        T1-->>Pipe: Cached lines / hypotheses (skip neural inference)
    else Tier 1 miss
        Pipe->>T2: Check non-CRNN static boilerplate region
        Note right of T2: Two-stage gate: dHash <= 2 AND<br/>SSIM >= 0.96, aspect diff <= 2%, ink parity
        alt Tier 2 verified hit
            T2-->>Pipe: Reuse verified boilerplate text
        else Compute OCR
            Pipe->>T4: Query per-writer lexicon & word prototypes (classical-hog-proj-v1)
            Pipe->>Pipe: Run detector / router / reader(s) / ROVER
            Pipe->>DB: Persist Tier 1 (and verified Tier 2 for non-CRNN engines)
        end
    end
    Pipe->>T3: Lookup coherence / LLM decision key (redacted metadata)
    alt Tier 3 hit
        T3-->>Pipe: Cached edits / audit payload
    else Tier 3 miss
        Pipe->>Pipe: Run optional post-processor
        Pipe->>DB: Persist Tier 3 decision (strict secret check)
    end
    Pipe->>T4: Deterministic page-order replay of lexicon, bigrams, and agreement stats
```

> **Isolation invariant:** Partial `crnn` hypotheses produced under `routing_mode="cascade"` are never written under the full-page Tier 1 key, and Tier 2 static-region caching is disabled for case-unaware / HTR-only engines (`_tier2_allowed_for_engine`).

---

## 4. CPU Concurrency, Thread Partitioning & Cooperative Cancellation

Designed for a typical 4-physical-core / 8-logical-thread CPU laptop without oversubscribing OpenMP/ORT pools or tiling pages at seams.

```mermaid
flowchart TD
    Req["Multi-Page Request\n(pages_bgr, opts)"] --> Gate{"page_workers > 1 AND\npages >= 2 AND\nfree RAM >= 1536 MB?"}

    Gate -->|"No (default: PAGE_WORKERS=1)"| Seq["Single Process (4-core budget)\nDOCDIGITIZE_ORT_THREADS <= 4"]
    Seq --> Det1["ONNX PP-OCRv6_small_det\n(4 intra-op threads, sequential)"]
    Det1 --> LinePar["SC-018-07 Concurrent Line Reading\nShared 1-thread ORT session\n(allow_spinning=0, up to 4 workers)\nWidest-first (LPT) ThreadPoolExecutor"]
    LinePar --> FastBeam["SC-019-01 Pruned Beam-20 Decode\n(blank-run collapse releases GIL quickly)"]

    Gate -->|"Yes (capped at 2 processes)"| Par["ProcessPoolExecutor (2 workers)\nparallel_pages.py"]
    Par --> W1["Worker 1\nORT=2, OMP=2, MKL=2\nCRNN_LINE_WORKERS=1"]
    Par --> W2["Worker 2\nORT=2, OMP=2, MKL=2\nCRNN_LINE_WORKERS=1"]
    W1 --> Replay["Deterministic Page-Order Replay\n_replay_writer_observations()"]
    W2 --> Replay

    Cancel["Cancel Event / Client Disconnect\njobs.Job.progress()"] -.->|"raises Cancelled"| Det1
    Cancel -.->|"cancel_event.set()"| LinePar
    Cancel -.->|"cancel_futures=True"| Par
```

> **Why page-space quadrant splitting is not used:** On `PP-OCRv6_small_det` (`2016×1408`, zero-overlap ideal bound), splitting into 2 halves gave only `1.09×` and 4 quadrants only `1.14×` — and drops below `1.0×` once border overlap is added to protect words, descenders, and tables from seam cuts. Post-detection LPT line concurrency + multi-process page execution avoid seam errors entirely.
