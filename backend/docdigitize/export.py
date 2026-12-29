"""Exports: plain text, Markdown, JSON, ALTO XML, PAGE XML and a searchable PDF.

ALTO (Analyzed Layout and Text Object, v4) is the format libraries and archives use for OCR'd
pages: every line and word with its position and confidence. PAGE XML (2019) is what HTR tools such
as Transkribus and eScriptorium import, so a page can be corrected further there. The searchable PDF is the scanned
page with an invisible text layer on top, so the PDF looks like the original but can be searched
and copied. All of them keep the transcript tied to where it is on the page.

Every export writes the *final* text (spec 008): the reviewer's decisions, then the LLM
correction, then the consensus (`review.final_lines` / `review.final_words`).
"""
from __future__ import annotations

import csv
import io
import json
import math
import re
import zipfile
from functools import lru_cache
from xml.sax.saxutils import escape, quoteattr

from PIL import Image

from . import tables
from .review import final_lines, final_words
from .security import neutralize_csv_cell

PAGE_NS = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"


def _final_word_rows(run: dict, page: dict):
    """(line, [(word index, word, final text)]) per line, leaving out words removed in review."""
    finals = final_words(run, page)
    for line, texts in zip(page["lines"], finals):
        yield line, [(wi, w, t) for wi, (w, t) in enumerate(zip(line["words"], texts)) if t]


def _table_dict_to_plain_text(tbl: dict) -> str:
    grid = _table_dict_to_csv_rows(tbl)
    if not grid:
        return ""
    widths = [max((len(re.sub(r"[\r\n]+", " ", row[c]).strip()) for row in grid), default=0) for c in range(len(grid[0]))]
    out: list[str] = []
    for ri, row in enumerate(grid):
        cells = [re.sub(r"[\r\n]+", " ", row[c]).strip().ljust(widths[c]) for c in range(len(row))]
        out.append(" | ".join(cells).rstrip())
        if ri == 0 and len(grid) > 1:
            out.append("-+-".join("-" * max(1, widths[c]) for c in range(len(row))))
    return "\n".join(out)


def to_text(run: dict) -> str:
    parts: list[str] = []
    for p in run["pages"]:
        flines = final_lines(run, p)
        ptables = p.get("tables") or []
        if ptables:
            blocks = tables.interleave_lines_and_tables(p.get("lines") or [], flines, ptables)
            page_chunks: list[str] = []
            for b in blocks:
                if b["kind"] == "table":
                    txt = _table_dict_to_plain_text(b["table"])
                    if txt:
                        page_chunks.append(txt)
                else:
                    page_chunks.append(b["text"])
            parts.append("\n".join(page_chunks))
        else:
            parts.append("\n".join(x for x in flines if x))
    return "\n\n".join(parts).strip() + "\n"


def to_markdown(run: dict) -> str:
    src = run["source"]
    head = [f"# {src['name']}", "",
            f"- Engines: {', '.join(run['engines_used'])}",
            f"- Mean word confidence: {run['summary']['mean_conf'] * 100:.0f}%",
            f"- Detector: {run['pages'][0]['detector'] if run['pages'] else '-'}"]
    if run.get("correction"):
        c = run["correction"]
        head.append(f"- Correction: {c['mode']} ({c['provider']} {c['model']}), {c['changed_words']} words changed")
    if run.get("review"):
        r = run["review"]["summary"]
        head.append(f"- Reviewed: {r['decided']} words, {r['changed']} changed "
                    f"({r['flagged_decided']} of {r['flagged']} flagged words checked)")
    body = []
    for p in run["pages"]:
        if len(run["pages"]) > 1:
            body += ["", f"## Page {p['index'] + 1}"]
        flines = final_lines(run, p)
        ptables = p.get("tables") or []
        if ptables:
            blocks = tables.interleave_lines_and_tables(p.get("lines") or [], flines, ptables)
            body.append("")
            for b in blocks:
                if b["kind"] == "table":
                    md_tbl = _table_dict_to_markdown(b["table"])
                    if md_tbl:
                        body += ["", md_tbl, ""]
                else:
                    body.append(b["text"] + "  ")
            # Emit any unsupported/empty tables that interleave_lines_and_tables skipped.
            for tbl in ptables:
                if int(tbl.get("rows") or 0) <= 0 or int(tbl.get("cols") or 0) <= 0:
                    md_tbl = _table_dict_to_markdown(tbl)
                    if md_tbl:
                        body += ["", md_tbl]
        else:
            body += ["", *[(x + "  ") for x in flines if x]]  # two spaces = Markdown line break
    return "\n".join(head + body) + "\n"


def _safe_region_box(raw, w: int, h: int) -> tuple[int, int, int, int]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return (0, 0, w, h)
    vals: list[int] = []
    for v in raw:
        if isinstance(v, bool):
            return (0, 0, w, h)
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return (0, 0, w, h)
        if not math.isfinite(fv):
            return (0, 0, w, h)
        vals.append(int(round(fv)))
    x0, y0, x1, y1 = vals
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return (x0, y0, x1, y1)


def _escape_md_cell(text: str) -> str:
    return re.sub(r"[\r\n]+", " ", text).strip().replace("\\", r"\\").replace("|", r"\|")


def _table_dict_to_csv_rows(tbl: dict) -> list[list[str]]:
    rows = int(tbl.get("rows") or 0)
    cols = int(tbl.get("cols") or 0)
    if rows <= 0 or cols <= 0:
        return []
    grid = [["" for _ in range(cols)] for _ in range(rows)]
    for cell in tbl.get("cells") or []:
        r = int(cell.get("row", 0))
        c = int(cell.get("col", 0))
        if 0 <= r < rows and 0 <= c < cols:
            raw_text = cell.get("text")
            grid[r][c] = "" if raw_text is None else str(raw_text)
    return grid


def _table_dict_to_markdown(tbl: dict) -> str:
    lines: list[str] = []
    if not tbl.get("supported", True):
        warnings = "; ".join(str(w).replace("-->", "-- >") for w in (tbl.get("warnings") or ["irregular structure"]))
        lines.append(f"<!-- unsupported table structure: {warnings} -->")
    grid = _table_dict_to_csv_rows(tbl)
    if not grid:
        return "\n".join(lines)

    def _fmt(row: list[str]) -> str:
        return "| " + " | ".join(_escape_md_cell(cell) for cell in row) + " |"

    lines.append(_fmt(grid[0]))
    lines.append("| " + " | ".join("---" for _ in grid[0]) + " |")
    for row in grid[1:]:
        lines.append(_fmt(row))
    return "\n".join(lines)


def to_tables_csv(run: dict) -> str:
    """Export all detected tables across pages as CSV text (blank line separating tables)."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    first = True
    for p in run.get("pages") or []:
        for tbl in p.get("tables") or []:
            grid = _table_dict_to_csv_rows(tbl)
            if not grid:
                continue
            if not first:
                buf.write("\n")
            first = False
            for row in grid:
                writer.writerow([neutralize_csv_cell(cell) for cell in row])
    return buf.getvalue()


def _ordered_regions(page: dict) -> list[dict]:
    struct = page.get("structure")
    if not struct:
        return []
    regions = struct.get("regions") or []
    valid_regions = [r for r in regions if isinstance(r.get("id"), str) and r["id"]]
    if len(valid_regions) <= 1:
        return []
    by_id = {r["id"]: r for r in valid_regions}
    ro = struct.get("reading_order") or []
    if ro:
        ordered: list[dict] = []
        seen: set[str] = set()
        for e in sorted(ro, key=lambda x: x.get("index", 0)):
            rid = e.get("region_id")
            if rid in by_id and rid not in seen:
                ordered.append(by_id[rid])
                seen.add(rid)
        for r in valid_regions:
            if r["id"] not in seen:
                ordered.append(r)
                seen.add(r["id"])
        return ordered
    return sorted(valid_regions, key=lambda r: r.get("reading_order", 0))


def to_json(run: dict) -> str:
    return json.dumps(run, indent=1, ensure_ascii=False)


def _clamp_box(box, w: int, h: int) -> tuple[int, int, int, int]:
    max_w = max(0, int(w))
    max_h = max(0, int(h))
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return 0, 0, max_w, max_h
    vals: list[float] = []
    for v in box:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return 0, 0, max_w, max_h
        vals.append(float(v))
    x0, y0, x1, y1 = vals
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    cx0 = min(max(0, round(x0)), max_w)
    cy0 = min(max(0, round(y0)), max_h)
    cx1 = min(max(cx0, round(x1)), max_w)
    cy1 = min(max(cy0, round(y1)), max_h)
    return cx0, cy0, cx1, cy1


def _alto_lines(page_index: int, rows, pw: int, ph: int, out: list[str]) -> None:
    for line, words in rows:
        x0, y0, x1, y1 = _clamp_box(line["box"], pw, ph)
        out.append(f'          <TextLine ID="p{page_index}_l{line["id"]}" HPOS="{x0}" VPOS="{y0}" WIDTH="{x1 - x0}" HEIGHT="{y1 - y0}">')
        for n, (wi, w, text) in enumerate(words):
            bx0, by0, bx1, by1 = _clamp_box(w.get("box") or line["box"], pw, ph)
            out.append(f'            <String ID="p{page_index}_l{line["id"]}_w{wi}" CONTENT={quoteattr(text)} '
                       f'HPOS="{bx0}" VPOS="{by0}" WIDTH="{bx1 - bx0}" HEIGHT="{by1 - by0}" WC="{w["conf"]:.3f}"/>')
            if n < len(words) - 1:
                out.append("            <SP/>")
        out.append("          </TextLine>")


def to_alto(run: dict) -> str:
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#" '
           'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
           'xsi:schemaLocation="http://www.loc.gov/standards/alto/ns-v4# http://www.loc.gov/standards/alto/v4/alto-4-3.xsd">',
           "  <Description><MeasurementUnit>pixel</MeasurementUnit>",
           f"    <sourceImageInformation><fileName>{escape(run['source']['name'])}</fileName></sourceImageInformation>",
           "    <OCRProcessing ID=\"ocr\"><ocrProcessingStep><processingSoftware>"
           f"<softwareName>docdigitize {escape(run['version'])} ({escape(', '.join(run['engines_used']))}, ROVER)</softwareName>"
           "</processingSoftware></ocrProcessingStep></OCRProcessing>",
           "  </Description>", "  <Layout>"]
    for p in run["pages"]:
        pw, ph = p["width"], p["height"]
        out.append(f'    <Page ID="p{p["index"]}" PHYSICAL_IMG_NR="{p["index"] + 1}" WIDTH="{pw}" HEIGHT="{ph}">')
        out.append(f'      <PrintSpace HPOS="0" VPOS="0" WIDTH="{pw}" HEIGHT="{ph}">')
        rows = list(_final_word_rows(run, p))
        regions = _ordered_regions(p)
        if regions:
            by_lid = {line["id"]: (line, words) for line, words in rows}
            used_lids: set[int] = set()
            for r in regions:
                r_rows = [by_lid[lid] for lid in (r.get("line_ids") or []) if lid in by_lid and lid not in used_lids]
                if not r_rows:
                    continue
                for line, _ in r_rows:
                    used_lids.add(line["id"])
                rx0, ry0, rx1, ry1 = _safe_region_box(r.get("box"), pw, ph)
                out.append(f'        <TextBlock ID={quoteattr(r["id"])} HPOS="{rx0}" VPOS="{ry0}" WIDTH="{rx1 - rx0}" HEIGHT="{ry1 - ry0}">')
                _alto_lines(p["index"], r_rows, pw, ph, out)
                out.append("        </TextBlock>")
            leftover = [(line, words) for line, words in rows if line["id"] not in used_lids]
            if leftover:
                out.append(f'        <TextBlock ID="p{p["index"]}_b0">')
                _alto_lines(p["index"], leftover, pw, ph, out)
                out.append("        </TextBlock>")
        elif rows:
            out.append(f'        <TextBlock ID="p{p["index"]}_b0">')
            _alto_lines(p["index"], rows, pw, ph, out)
            out.append("        </TextBlock>")
        out += ["      </PrintSpace>", "    </Page>"]
    out += ["  </Layout>", "</alto>"]
    return "\n".join(out) + "\n"


def _points(quad, w: int, h: int) -> str:
    """PAGE points are non-negative integers; a rotated line quad can poke past the page edge."""
    return " ".join(f"{min(w, max(0, round(x)))},{min(h, max(0, round(y)))}" for x, y in quad)


def _box_points(b, w: int, h: int) -> str:
    x0, y0, x1, y1 = b
    return _points([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], w, h)


def to_page_xml(run: dict, page: dict, image_name: str) -> str:
    """One page as PAGE XML 2019: a TextRegion of TextLines (Coords = the line quad), each with its
    Words (Coords = the word box, TextEquiv conf = the vote share) and the line's final text."""
    pid = f"p{page['index']}"
    lines = list(_final_word_rows(run, page))
    texts = final_lines(run, page)
    w, h = page["width"], page["height"]
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           f'<PcGts xmlns="{PAGE_NS}" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
           f'xsi:schemaLocation="{PAGE_NS} {PAGE_NS}/pagecontent.xsd">',
           "  <Metadata>",
           f"    <Creator>docdigitize {escape(run['version'])} ({escape(', '.join(run['engines_used']))}, ROVER)</Creator>",
           f"    <Created>{escape(run['created_at'])}</Created>",
           f"    <LastChange>{escape((run.get('review') or {}).get('updated_at') or run['created_at'])}</LastChange>",
           "  </Metadata>",
           f'  <Page imageFilename={quoteattr(image_name)} imageWidth="{w}" imageHeight="{h}">']
    regions = _ordered_regions(page)
    if regions:
        by_lid = {line["id"]: ((line, words), text) for (line, words), text in zip(lines, texts)}
        emitted_regions: list[tuple[dict, list[tuple[tuple[dict, list], str]]]] = []
        used_lids: set[int] = set()
        for r in regions:
            r_items = [by_lid[lid] for lid in (r.get("line_ids") or []) if lid in by_lid and lid not in used_lids]
            if not r_items:
                continue
            for (line, _), _ in r_items:
                used_lids.add(line["id"])
            emitted_regions.append((r, r_items))
        leftover = [item for item in zip(lines, texts) if item[0][0]["id"] not in used_lids]
        if leftover:
            emitted_regions.append(({"id": f"{pid}_r_other", "region_type": "paragraph", "box": [0, 0, w, h]}, leftover))
        if emitted_regions:
            out.append("    <ReadingOrder>")
            out.append(f'      <OrderedGroup id="{pid}_ro">')
            for idx, (r, _) in enumerate(emitted_regions):
                out.append(f'        <RegionRefIndexed index="{idx}" regionRef={quoteattr(r["id"])}/>')
            out.append("      </OrderedGroup>")
            out.append("    </ReadingOrder>")
        for r, r_items in emitted_regions:
            rtype = r.get("region_type") or "paragraph"
            page_type = rtype if rtype in ("heading", "paragraph", "footnote") else ("marginalia" if rtype == "marginal" else "paragraph")
            rbox = _safe_region_box(r.get("box"), w, h)
            out.append(f'    <TextRegion id={quoteattr(r["id"])} type="{page_type}">')
            out.append(f'      <Coords points="{_box_points(rbox, w, h)}"/>')
            for (line, words), text in r_items:
                lid = f"{pid}_l{line['id']}"
                quad = line.get("quad") or []
                out.append(f'      <TextLine id="{lid}">')
                out.append(f'        <Coords points="{_points(quad, w, h) if len(quad) >= 3 else _box_points(line["box"], w, h)}"/>')
                for wi, word, wtext in words:
                    out.append(f'        <Word id="{lid}_w{wi}">')
                    out.append(f'          <Coords points="{_box_points(word.get("box") or line["box"], w, h)}"/>')
                    out.append(f'          <TextEquiv conf="{word["conf"]:.3f}"><Unicode>{escape(wtext)}</Unicode></TextEquiv>')
                    out.append("        </Word>")
                out.append(f'        <TextEquiv conf="{line["conf"]:.3f}"><Unicode>{escape(text)}</Unicode></TextEquiv>')
                out.append("      </TextLine>")
            out.append(f"      <TextEquiv><Unicode>{escape(chr(10).join(t for _, t in r_items if t))}</Unicode></TextEquiv>")
            out.append("    </TextRegion>")
        out += ["  </Page>", "</PcGts>"]
        return "\n".join(out) + "\n"
    out += [f'    <TextRegion id="{pid}_r0" type="paragraph">',
            f'      <Coords points="0,0 {w},0 {w},{h} 0,{h}"/>']
    for (line, words), text in zip(lines, texts):
        lid = f"{pid}_l{line['id']}"
        quad = line.get("quad") or []
        out.append(f'      <TextLine id="{lid}">')
        out.append(f'        <Coords points="{_points(quad, w, h) if len(quad) >= 3 else _box_points(line["box"], w, h)}"/>')
        for wi, word, wtext in words:
            out.append(f'        <Word id="{lid}_w{wi}">')
            out.append(f'          <Coords points="{_box_points(word.get("box") or line["box"], w, h)}"/>')
            out.append(f'          <TextEquiv conf="{word["conf"]:.3f}"><Unicode>{escape(wtext)}</Unicode></TextEquiv>')
            out.append("        </Word>")
        out.append(f'        <TextEquiv conf="{line["conf"]:.3f}"><Unicode>{escape(text)}</Unicode></TextEquiv>')
        out.append("      </TextLine>")
    out.append(f"      <TextEquiv><Unicode>{escape(chr(10).join(t for t in texts if t))}</Unicode></TextEquiv>")
    out += ["    </TextRegion>", "  </Page>", "</PcGts>"]
    return "\n".join(out) + "\n"


def to_page(run: dict, stem: str) -> tuple[bytes, str, str]:
    """PAGE XML holds one page per file: one page is an .xml, several are a .zip of them.
    Returns (body, media type, file name)."""
    pages = run["pages"]
    if len(pages) == 1:
        return to_page_xml(run, pages[0], run["source"]["name"]).encode(), "application/xml", f"{stem}.xml"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in pages:
            image = f"{stem}_p{p['index'] + 1}.jpg"
            z.writestr(f"{stem}_p{p['index'] + 1}.xml", to_page_xml(run, p, image))
    return buf.getvalue(), "application/zip", f"{stem}_page.zip"


# "1.2 History", "3. Results"; not "3 apples" or "10 m/s".
_SECTION_HEADING_RE = re.compile(r"^\d+(?:(?:\.\d+)+\.?|\.)\s+[A-Z]")


def _is_heading_line(line: dict, text: str, region_types: dict[str, str]) -> bool:
    rid = line.get("region_id")
    if rid and region_types.get(rid) == "heading":
        return True
    stripped = text.strip()
    if len(stripped) <= 96 and _SECTION_HEADING_RE.match(stripped):
        return True
    return False


# (regular, bold) fonts with Greek and maths signs, by platform. None is bundled.
_PDF_FONTS = (
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
    ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
)


@lru_cache(maxsize=1)
def _pdf_fonts() -> tuple[str, str, frozenset[int] | None]:
    """(regular, bold, supported code points); Helvetica with None when no Unicode font is installed."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFError, TTFont

    for regular, bold in _PDF_FONTS:
        try:
            faces = [TTFont("DocSans", regular), TTFont("DocSans-Bold", bold)]
        except (TTFError, OSError):
            continue
        for face in faces:
            pdfmetrics.registerFont(face)
        return "DocSans", "DocSans-Bold", frozenset(faces[0].face.charToGlyph) & frozenset(faces[1].face.charToGlyph)
    return "Helvetica", "Helvetica-Bold", None


def _pdf_text(text: str, supported: frozenset[int] | None) -> str:
    """The text with each character the PDF font cannot draw replaced by "?"."""
    if supported is None:  # built-in Helvetica draws the Windows-1252 set
        return text.replace("\u2212", "-").encode("cp1252", "replace").decode("cp1252")
    return "".join(ch if ch.isspace() or ord(ch) in supported else "?" for ch in text)


def to_digitized_pdf(run: dict) -> bytes:
    """Clean typeset PDF containing visible final text and rendered vector tables in reading order.

    Does NOT embed the scanned page image (use `to_pdf` / `?mode=searchable` for that).
    """
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, TableStyle
    from reportlab.platypus import Table as RLTable

    font, font_bold, supported = _pdf_fonts()

    def _safe(text: str) -> str:
        return _pdf_text(text, supported)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title=_safe(str(run["source"]["name"])),
        creator=f"docdigitize {run['version']}",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Title"],
        fontName=font_bold,
        fontSize=15,
        leading=19,
        textColor=colors.HexColor("#0F172A"),
        alignment=0,
        spaceAfter=4,
    )
    meta_style = ParagraphStyle(
        "DocMeta",
        parent=styles["Normal"],
        fontName=font,
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#64748B"),
        spaceAfter=12,
    )
    page_hdr_style = ParagraphStyle(
        "PageHeader",
        parent=styles["Heading2"],
        fontName=font_bold,
        fontSize=12,
        leading=15,
        textColor=colors.HexColor("#1E293B"),
        spaceBefore=6,
        spaceAfter=6,
    )
    heading_style = ParagraphStyle(
        "LineHeading",
        parent=styles["Heading3"],
        fontName=font_bold,
        fontSize=11,
        leading=14.5,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=8,
        spaceAfter=3,
    )
    body_style = ParagraphStyle(
        "BodyLine",
        parent=styles["Normal"],
        fontName=font,
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=2,
    )
    cell_style = ParagraphStyle(
        "CellText",
        parent=styles["Normal"],
        fontName=font,
        fontSize=9,
        leading=11.5,
        textColor=colors.HexColor("#1E293B"),
    )
    cell_hdr_style = ParagraphStyle(
        "CellHeader",
        parent=cell_style,
        fontName=font_bold,
        textColor=colors.HexColor("#0F172A"),
    )

    story: list = []
    src_name = _safe(str(run["source"]["name"]))
    engines_str = ", ".join(run.get("engines_used") or []) or "-"
    mean_conf = float((run.get("summary") or {}).get("mean_conf", 0.0)) * 100.0
    n_pages = len(run.get("pages") or [])
    story.append(Paragraph(escape(src_name), title_style))
    story.append(
        Paragraph(
            escape(f"Digitized by docdigitize {run['version']} | Engines: {engines_str} | Mean conf: {mean_conf:.0f}% | Pages: {n_pages}"),
            meta_style,
        )
    )

    for pi, p in enumerate(run.get("pages") or []):
        if pi > 0:
            story.append(PageBreak())
        if n_pages > 1:
            story.append(Paragraph(f"Page {int(p.get('index', pi)) + 1}", page_hdr_style))

        region_types: dict[str, str] = {}
        struct = p.get("structure") or {}
        for reg in struct.get("regions") or []:
            if isinstance(reg, dict) and isinstance(reg.get("id"), str):
                region_types[reg["id"]] = str(reg.get("region_type") or "")

        flines = final_lines(run, p)
        blocks = tables.interleave_lines_and_tables(p.get("lines") or [], flines, p.get("tables") or [])
        if not blocks:
            story.append(Paragraph("<i>(No text recognized on this page.)</i>", body_style))
            continue

        prev_y1: float | None = None
        for b in blocks:
            if b["kind"] == "line":
                text = _safe(b["text"])
                ln = b["line"]
                box = b.get("box") or [0, 0, 0, 0]
                if prev_y1 is not None and len(box) == 4:
                    gap = float(box[1]) - prev_y1
                    lh = max(12.0, float(box[3]) - float(box[1]))
                    if gap > 0.75 * lh:
                        story.append(Spacer(1, 7))
                style = heading_style if _is_heading_line(ln, text, region_types) else body_style
                story.append(Paragraph(escape(text), style))
                if len(box) == 4:
                    prev_y1 = float(box[3])
            else:
                tbl = b["table"]
                rows = int(tbl.get("rows") or 0)
                cols = int(tbl.get("cols") or 0)
                if rows <= 0 or cols <= 0:
                    continue
                story.append(Spacer(1, 8))
                grid: list[list] = [[Paragraph("", cell_style) for _ in range(cols)] for _ in range(rows)]
                spans: list[tuple[str, tuple[int, int], tuple[int, int]]] = []
                col_char_weights = [1] * cols
                for cell in tbl.get("cells") or []:
                    r = int(cell.get("row", 0))
                    c = int(cell.get("col", 0))
                    rs = max(1, int(cell.get("row_span", 1)))
                    cs = max(1, int(cell.get("col_span", 1)))
                    if not (0 <= r < rows and 0 <= c < cols):
                        continue
                    raw_txt = "" if cell.get("text") is None else str(cell.get("text"))
                    safe_txt = escape(_safe(raw_txt)).replace("\n", "<br/>")
                    cstyle = cell_hdr_style if r == 0 else cell_style
                    grid[r][c] = Paragraph(safe_txt, cstyle)
                    max_seg = max((len(seg) for seg in raw_txt.splitlines()), default=1)
                    col_char_weights[c] = max(col_char_weights[c], min(40, max(2, max_seg)))
                    if rs > 1 or cs > 1:
                        r_end = min(rows - 1, r + rs - 1)
                        c_end = min(cols - 1, c + cs - 1)
                        spans.append(("SPAN", (c, r), (c_end, r_end)))

                total_w = float(sum(col_char_weights)) or float(cols)
                col_widths = [max(0.35 * inch, (w_val / total_w) * doc.width) for w_val in col_char_weights]
                scale = doc.width / sum(col_widths) if sum(col_widths) > doc.width else 1.0
                col_widths = [cw * scale for cw in col_widths]

                has_header = rows > 1
                rl_tbl = RLTable(grid, colWidths=col_widths, repeatRows=1 if has_header else 0)
                tstyle = [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEF2F7")),
                    ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
                tstyle.extend(spans)
                rl_tbl.setStyle(TableStyle(tstyle))
                # ReportLab breaks tables only between rows: a row (or rows joined by a span) taller
                # than the page cannot be drawn, so such a table is written out as text instead.
                _, total_h = rl_tbl.wrap(doc.width, doc.height)
                row_h = list(rl_tbl._rowHeights)
                tallest = max(row_h) + (row_h[0] if has_header else 0)
                tall_span = any(end[1] > start[1] for _, start, end in spans)
                if tallest > doc.height - 12 or (tall_span and total_h > doc.height - 12):
                    for row in _table_dict_to_csv_rows(tbl):
                        text = " | ".join(re.sub(r"[\r\n]+", " ", v).strip() for v in row)
                        story.append(Paragraph(escape(_safe(text)), body_style))
                else:
                    story.append(rl_tbl)
                story.append(Spacer(1, 8))
                tbox = tbl.get("box")
                if isinstance(tbox, (list, tuple)) and len(tbox) == 4:
                    prev_y1 = float(tbox[3])

    doc.build(story)
    return buf.getvalue()


def to_pdf(run: dict, page_images: list[bytes]) -> bytes:
    """One PDF page per document page: the image (deskewed when available so it matches the line
    box coordinate space, falling back to original), plus each line as invisible text stretched over
    its box (text render mode 3), so search and copy-paste find the words where they are."""
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase.pdfmetrics import stringWidth
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.setTitle(run["source"]["name"])
    c.setCreator(f"docdigitize {run['version']}")
    for p, jpeg in zip(run["pages"], page_images):
        with Image.open(io.BytesIO(jpeg)) as im:
            w, h = im.size
        scale = 72 / 150  # treat the page as 150 dpi
        pw, ph = w * scale, h * scale
        src_w = p.get("width") or w
        src_h = p.get("height") or h
        sx = (w / src_w) * scale
        sy = (h / src_h) * scale
        c.setPageSize((pw, ph))
        c.drawImage(ImageReader(io.BytesIO(jpeg)), 0, 0, pw, ph)
        texts = final_lines(run, p)
        for line, text in zip(p["lines"], texts):
            if not text:
                continue
            bx0, by0, bx1, by1 = line["box"]
            x0, x1 = bx0 * sx, bx1 * sx
            y0, y1 = by0 * sy, by1 * sy
            size = max(4.0, (y1 - y0) * 0.75)
            t = c.beginText()
            t.setTextRenderMode(3)  # invisible
            t.setFont("Helvetica", size)
            natural = stringWidth(text, "Helvetica", size)
            t.setHorizScale(100 * (x1 - x0) / natural if natural and x1 > x0 else 100)
            t.setTextOrigin(x0, ph - y1 + (y1 - y0) * 0.2)
            t.textOut(text)
            c.drawText(t)
        c.showPage()
    c.save()
    return buf.getvalue()
