# ADR-0001: Detect lines once, read the same crops with every engine

Status: accepted (v3)

**Context.** In v2 each engine found its own text regions, and the outputs were aligned by line index.
EasyOCR's "lines" are words, so the ensemble voted across unrelated text and scored a CER of 157% on the samples.

**Decision.** PP-OCRv6_medium_det finds the lines (`layout.group_lines` merges pieces that sit on one baseline).
Every engine reads those crops. If Paddle is unavailable, the HTR word detector, clustered into lines,
is the fallback.

**Consequences.**
- ROVER compares readings of the same ink.
- Detection quality is a single point of failure, so the collapsed-line and whole-strip recovery
  in `engines/paddle.py` matter.
- Multi-column layout is out of scope until a layout model (PP-StructureV3) is added.
