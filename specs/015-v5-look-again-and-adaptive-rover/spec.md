# 015 — v5: a reader that looks again, and voting that adapts to the line

Status: draft (no code, no GPU use; sections marked OPEN wait for a measurement) · Code: `models/`,
`backend/docdigitize/rover.py`, `eval/` · Tests: added with the code, scenario by scenario

## Why
Our reader squeezes 16 rows of image features into one vector per column before its first Conformer block. Detail lost
there cannot come back, however deep the network. ROVER has a similar limit: its engine weights are fixed, although
the best engine for clean handwriting is not the best one for a printed or damaged line.

v5 is the last large training run planned for this project, so ideas are tested cheaply first and dropped by rules
written down in advance.

## Part 1: Look-Again reader

### SC-015-01 A shared block loops, and each loop reads the image features again
After a few normal blocks, one block with shared weights runs several times. Before each loop, a query made from the
current state attends to the 16-row feature map near its own column. The gate starts at zero, so an untrained
re-read changes nothing. Padding and masked columns stay hidden from the re-read.

### SC-015-02 The claim is tested against its closest alternatives
Claim: at equal CPU time and training data, a weight-shared CTC loop that queries 2D features from its state has lower
CER than the same loop fed collapsed 1D features, and the advantage disappears when the query ignores the state.
- Arms: plain, loop only, loop + 1D, 2D with a fixed query, 2D with a state query.
- Baselines at equal compute and at equal parameters. More loops never count as a gain by themselves.

### SC-015-03 Paired training (CR-CTC)
Two differently masked copies of one warped line are trained to agree (two CTC losses and a symmetric KL term,
arXiv 2410.05101). It adds nothing at reading time. It is compared at equal training compute.

### SC-015-04 Pilot rules
- Each arm trains 6 epochs, and at least 5, before a decision on accuracy. Earlier stops are only for faults: NaN, a
  loss that does not fall, or blank output.
- Dropped at the end: the 2D state query if it beats loop + 1D by less than 0.15 CER points, paired training if it
  gains less than 0.1 points. An arm whose gap is still closing is "unclear": its curve goes to the owner.
- Final choices use a slice of training data frozen before the pilots, because validation half B has been used often.
- OPEN: laptop results (speed, small learning tests).

## Part 2: adaptive ROVER

### SC-015-05 Weights follow the input
The vote uses only what the app knows about a line: the readings, their confidences, their agreement, image quality and
the reader's own probabilities. The user can see why an engine got its weight.

### SC-015-06 It must earn its place
- Test set: clean handwriting (validation half B), damaged handwriting, printed text, and codes, prices and dates.
  Methods are fitted on one half, by blocks; the other half is scored once, for the finalists only.
- Default only if the 95% interval of the mean CER change over the four groups is wholly below zero, clean handwriting
  gets no worse than +0.1 points, and it still works when an engine is missing.
- Damaged, printed and code lines are made by script. They show robustness, not accuracy on real scans.
- Result (2026-12-27, `docs/findings.md`): four designs were tried. Word-level trust (mean CER 3.18% to 2.63%, two engines, about 2 ms) and
  reader-checked voting (to 2.33%, with Tesseract, about 48 ms plus Tesseract) meet the first two conditions. One weight per line and learning
  from agreement alone were dropped.

### SC-015-07 Two steps into the app, fitted to the reader that ships
1. Word-level trust with the engines that run today, behind a setting, with the reason for each choice shown.
2. Reader-checked voting. Tesseract runs only on lines that look printed.

Constants are stored with the hash of the reader they were fitted on. With another reader, the app uses the fixed weights. Every subset of
engines and missing confidences are tested, and real scans are checked before either becomes the default.

## Part 3: after the pilots

### SC-015-08 Later ideas, each with its own stop rule
- A small head that proposes edits to the reader's text: dropped below a 5% relative gain, or if it changes more than
  about 1% of correct words.
- Page memory: confident words on a page help uncertain ones.
- Fewer loops on easy lines, and disagreement between loops as a warning sign.

### SC-015-09 Budget (Colab units, at most 140; nothing is spent without the owner's go-ahead)
| Use | Units |
|---|---:|
| Laptop checks | 0 |
| Pilots | 40 |
| Main run | 45 |
| Equal-compute baseline or second seed | 35 |
| Reserve | 20 |

No main run if no pilot clearly beats v4. Pilots are timed in a smoke test first; if they need more than 40, the owner
sees the new figure before they start.

### SC-015-10 What a published result needs
Several seeds, equal-compute and equal-parameter baselines, a paired bootstrap by block or writer, a second dataset, CPU
time per line, and IAM test scored once at the end. Dataset licences are the owner's decision.

## Lessons from v4
OPEN: filled in when the v4 run ends.
