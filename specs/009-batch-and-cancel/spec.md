# 009 — Batch runs and a Stop that stops

Status: built · Tests: `backend/tests/test_jobs.py`, `client/src/lib/queue.test.ts`

## Why
The studio took one file at a time, so digitizing a notebook of phone photos meant many separate
runs: choose a file, press Digitize, wait, and repeat. Its Stop button also only stopped the
*browser* from waiting. The server kept the CPU busy for a run nobody wanted, and every later run
queued behind it.

## What

### SC-009-01 A run has an id from its first event
The streamed `POST /api/runs?stream=1` sends `{"type": "accepted", "run_id"}` before the `queued`
event. The id is the one the finished run gets.

### SC-009-02 Cancelling a run
`POST /api/runs/{id}/cancel` marks a running or waiting run as cancelled, and returns 202. The
pipeline checks the mark:
- before each stage;
- before each engine starts reading;
- between pages.

When it sees the mark, it stops. The stream then ends with `{"type": "cancelled", "run_id"}`, and
nothing is saved. A run that is waiting for the CPU is cancelled without ever starting. An unknown
or finished id returns 404 with `{error}`.

### SC-009-03 Active runs are listed
`GET /api/runs/active` lists the runs in progress or waiting:
`[{"run_id", "name", "state": "waiting"|"running", "stage", "page", "pages"}]`. A page reload can
show that work is still going on.

### SC-009-04 The batch queue (studio, `lib/queue.ts`)
Dropping or choosing several files adds them all to a queue. The queue holds items with a name, a
size and a state: `waiting`, `running`, `done` (with the run id), `failed` (with the message) or
`cancelled`. It runs them one at a time, in order.

These are pure functions with tests:
- `enqueue` drops a file that is already in the queue (same name, size and last-modified time)
  and files the backend will refuse (type, size), and says why for each;
- `nextWaiting` picks the next item to run;
- `settle` records how an item ended;
- `summary` gives the counts.

### SC-009-05 The queue panel (manual)
- With more than one file, the Document section shows the queue: each file's state, a link to
  its run when done, and a remove button while it waits.
- The button reads "Digitize 4 files".
- Stop cancels the current run on the server. The stopped file goes back to waiting with the rest,
  and a "Resume (N left)" button carries on.
- "Clear finished" removes the done items.
- The viewer shows the run that is going on.
- When the queue ends, the studio opens the last run. History has all of them.
