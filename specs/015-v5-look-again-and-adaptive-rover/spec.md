# 015 — v5: better data and language for the reader, and voting that adapts to the line

Status: draft (no code, no GPU use; sections marked OPEN wait for a measurement) · Code: `models/`,
`backend/docdigitize/rover.py`, `eval/` · Tests: added with the code, scenario by scenario

## Why
v4 changed the network and is level with v3 so far. Published results point the same way: for a reader of this size, what it has seen
matters more than its layers. Our synthetic training lines are a weak spot that costs nothing to see: English lines are random draws from
90 words in 18 fonts, and only 30% of the words in validation half B occur anywhere in 60,000 of them. v5 therefore puts data and
language first. The Look-Again design is no longer a planned pilot.

ROVER has its own limit: its engine weights are fixed, although the best engine for clean handwriting is not the best one for a printed
or damaged line.

v5 is the last large training run planned for this project, so ideas are tested cheaply first and dropped by rules written down in advance.

### Evidence (papers read for this revision; their numbers, their setups)
| Change | Reported effect on IAM CER unless noted | Source |
|---|---|---|
| Large synthetic pre-training, 17M lines, about 12,000 fonts, real web text | 4.35% to 2.97%, same model | arXiv 2602.17387 |
| Synthetic pre-training, 2.5M lines, 200 fonts, 3.6M-parameter CTC model | 5.20% to 5.05% | arXiv 2307.00664 |
| Fewer synthetic lines than 500,000 | worse (Arabic) | arXiv 2410.02179 |
| Text-context head used only in training | 4.87% to 4.19% | arXiv 2512.05021 |
| Character language model on a self-attention CTC reader | 3.53% to 2.75% | arXiv 2104.07787 |
| Reading a line in several sheared copies | 4.80% to 4.37% | arXiv 2307.00664 |
| Span masking; sharpness-aware training | 3.7% to 3.3%; 3.4% to 3.3% (validation) | arXiv 2409.08573 |
| Input height 48 to 96 pixels | most of the gain (historical text) | arXiv 2609.20064 |

The gains do not add up, and most start from a weaker model than ours. The second row shows that synthetic data can also bring very little.

## Part 1: the reader

### SC-015-01 Synthetic lines with real sentences and many hands
- Text: sentences from an open corpus. Any sentence that shares 8 words in a row with an IAM validation or test line is dropped
  (`models/build_lm.py` already does this). IAM's own source, the LOB corpus, is not used.
- Handwriting: the open "Wikipedia rendered as synthetic handwriting" set (about 800,000 lines, 24.7 GB, CC BY 4.0,
  zenodo.org/records/6536366), plus lines rendered with several hundred open-licence fonts.
- The published settings of the generator behind that set (github.com/herobd/handwriting_line_generation) name 747 IAM training pages, the
  same 747 as the standard training split and none from validation or test. Whether the released images were made with exactly that model is
  not confirmed. IAM is for non-commercial use, so using images learned from it is the owner's decision.
- Dates, prices and codes stay in the mix, so Hard-ASCII does not get worse.
- The order is synthetic plus real lines first, then real lines.

### SC-015-02 Language knowledge, in training and at reading time
- Training: a small head predicts each character from the image features and its neighbours on both sides. It is removed before export, so
  reading costs nothing extra.
- Reading: the n-gram model of Spec 014 is built from the same corpus and passes Gate 1 of that spec, or stays off. This needs no GPU.

### SC-015-03 Dictionary check on the reader's alternatives (first to build, no GPU)
- The reader's 20 best readings are compared, and each plain word missing from an English word list costs a penalty. Codes, capitals and
  words touching digits are left alone.
- Result (2026-12-27, `docs/findings.md`): v3 alone went from 3.34% to 2.87% CER on validation half B, change -0.47 [-0.58, -0.36], and WER from
  14.27% to 11.76%. Code, price and date lines did not change.
- It becomes a default only if the whole app, with voting on, improves in the same way, and codes and rare names get no worse. The user can
  see which words it changed.
- The n-gram model of SC-015-02 must beat this simple check, not just the plain reader.
- Slanted copies are not used by themselves (no clear gain). With the dictionary they reached 2.66%, for five passes of the reader.

### SC-015-04 Pilot rules
- Arms, one change each: v4 recipe; + SC-015-01 data; + text-context head; + 96-pixel input.
- Every arm gets the same number of training lines and the same fine-tuning on real lines, because pre-training only shows its value after it.
- Each arm trains 6 epochs, and at least 5, before a decision on accuracy. Earlier stops are only for faults: NaN, a
  loss that does not fall, or blank output.
- An arm is dropped if it gains less than 0.15 CER points. An arm whose gap is still closing is "unclear": its curve goes to the owner.
- Reading time stays within +25% of v3.
- Final choices use a slice of training data frozen before the pilots, because validation half B has been used often.

### SC-015-11 No GPU time spent waiting for images
Augmenting one full-size line takes about 59 ms of laptop CPU time; shrinking it to 64 pixels first takes that to about 10 ms. v4 trains at about
53 lines per second with four loader workers, which is roughly what loading alone would allow, so the GPU probably waits. This is not
confirmed on Colab. The smoke test measures GPU use first; images are shrunk before augmentation, with stroke width checked by eye.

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
- Look-Again (one shared block runs several times and looks at the 16-row image features again): not in the pilots. The laptop tests showed no
  gain (`docs/findings.md`). If the owner still wants it tried on real handwriting: 4 normal blocks and 2 loops against 8 plain blocks (about
  equal CPU time), with the connection open from the start, both for 6 epochs. More arms only if it wins.
- Paired training (CR-CTC, arXiv 2410.05101): dropped for now. In short laptop runs it lost to the same compute spent on more lines.
- A small head that proposes edits to the reader's text: dropped below a 5% relative gain, or if it changes more than
  about 1% of correct words.
- Page memory: confident words on a page help uncertain ones.
- Not planned: masked-image pre-training. The published recipe needs about 2,500 GPU hours and moved IAM from 7.0% to 6.9% (arXiv 2609.35473).

### SC-015-09 Budget (Colab units, at most 140; nothing is spent without the owner's go-ahead)
| Use | Units |
|---|---:|
| Dictionary check, language model, data checks (laptop) | 0 |
| Smoke test and loader fix | 3 |
| Pilots | 42 |
| Main run | 55 |
| Second seed or equal-compute baseline | 25 |
| Reserve | 15 |

At v4's speed, 800,000 lines cost about 11 units to read once, so SC-015-11 comes first. No main run if no pilot clearly beats v4. If the
smoke test shows that the pilots need more than 42, the owner sees the new figure before they start.

### SC-015-10 What a published result needs
Several seeds, equal-compute and equal-parameter baselines, a paired bootstrap by block or writer, a second dataset, CPU
time per line, and IAM test scored once at the end. Dataset licences are the owner's decision.

## Lessons from v4
- The run finished normally: 25 + 20 epochs for 31.2 units.
- Best CER on validation half A, which also picks the checkpoint: 2.66%. v3 has 2.67% on the same lines. Stage 1 alone reached 2.68%.
- In stage 2, CER stayed between 2.66% and 2.80% for all 20 epochs while training loss fell from 0.33 to 0.22. More epochs of the same data
  would probably not help.
- OPEN: the comparison with v3 on validation half B, CPU time and Hard-ASCII. That comparison decides whether v4 ships.
