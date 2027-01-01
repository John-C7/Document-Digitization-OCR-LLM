# Spec 024: Frozen sets of real handwritten notes

Two sets of real lines are frozen before anything is tuned on them: `real_notes_val` (settings may be chosen
on it) and `personal_test` (scoring only). A source folder holds the images and `lines.jsonl`, one
`{"id", "image", "text", "writer", "page"}` per line. Real pages are never committed; manifests go to
`eval/data/real/` (gitignored).

    uv --directory backend run python ../eval/freeze_real_set.py --source <folder> --name real_notes_val --train <images>

### SC-024-01 A frozen set is a manifest without text
`freeze(source, out, name, train_hashes, minimum)` writes `out/<name>.json` and returns it: line IDs, image
paths, writer, page, hashes of pixels and text, counts of lines, writers and pages, and how many training
hashes were checked. It holds no transcript. Fewer than `minimum` lines, a repeated ID, the same image twice,
a blank image, an empty label or an image outside the source folder is refused, and nothing is written.

### SC-024-02 A frozen set is never overwritten or silently changed
Freezing a name that exists is refused. `splits.load_real_set(out, name, source)` returns the lines only if
IDs, writer, page, pixels and text still match the manifest.

### SC-024-03 No image that training saw
An image whose pixels equal a training image's, or whose ink is near the same (`image_hashes`, distance at most
`NEAR_DISTANCE`), is refused. The near test finds re-saved, rescaled, re-bordered and brightened copies. It
does not find a rotated or re-photographed page, and its threshold was chosen on rendered lines only.

### SC-024-04 No page in two sets
A page (writer and page) or an image already in the other set's manifest under `out` is refused.

### SC-024-05 Non-ASCII labels are reported, not changed
The manifest lists the ID and code points of each label outside printable ASCII. Loading returns every label
exactly as stored.

### SC-024-06 `personal_test` is blocked from tuning
Lines of `real_notes_val` pass `require_tuning_items`; lines of `personal_test` are refused.

### SC-024-07 Intervals are resampled by writer or page
`cer_interval(items, hyps)` gives the pooled CER with a 95% bootstrap interval that resamples whole writers,
or whole pages when there is only one writer, and says which and how many. With one group there is no
interval. A set of one writer supports no claim about other writers.
