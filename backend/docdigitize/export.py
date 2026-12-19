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

import io
import json
import zipfile
from xml.sax.saxutils import escape, quoteattr

from PIL import Image

from .review import final_lines, final_words

PAGE_NS = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"


def _final_word_rows(run: dict, page: dict):
    """(line, [(word index, word, final text)]) per line, leaving out words removed in review."""
    finals = final_words(run, page)
    for line, texts in zip(page["lines"], finals):
        yield line, [(wi, w, t) for wi, (w, t) in enumerate(zip(line["words"], texts)) if t]


def to_text(run: dict) -> str:
    return "\n\n".join("\n".join(x for x in final_lines(run, p) if x) for p in run["pages"]).strip() + "\n"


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
        body += ["", *[(x + "  ") for x in final_lines(run, p) if x]]  # two spaces = Markdown line break
    return "\n".join(head + body) + "\n"


def to_json(run: dict) -> str:
    return json.dumps(run, indent=1, ensure_ascii=False)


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
        out.append(f'    <Page ID="p{p["index"]}" PHYSICAL_IMG_NR="{p["index"] + 1}" WIDTH="{p["width"]}" HEIGHT="{p["height"]}">')
        out.append(f'      <PrintSpace HPOS="0" VPOS="0" WIDTH="{p["width"]}" HEIGHT="{p["height"]}">')
        out.append(f'        <TextBlock ID="p{p["index"]}_b0">')
        for line, words in _final_word_rows(run, p):
            x0, y0, x1, y1 = line["box"]
            out.append(f'          <TextLine ID="p{p["index"]}_l{line["id"]}" HPOS="{x0}" VPOS="{y0}" WIDTH="{x1 - x0}" HEIGHT="{y1 - y0}">')
            for n, (wi, w, text) in enumerate(words):
                bx = w.get("box") or line["box"]
                out.append(f'            <String ID="p{p["index"]}_l{line["id"]}_w{wi}" CONTENT={quoteattr(text)} '
                           f'HPOS="{bx[0]}" VPOS="{bx[1]}" WIDTH="{bx[2] - bx[0]}" HEIGHT="{bx[3] - bx[1]}" WC="{w["conf"]:.3f}"/>')
                if n < len(words) - 1:
                    out.append("            <SP/>")
            out.append("          </TextLine>")
        out += ["        </TextBlock>", "      </PrintSpace>", "    </Page>"]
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
           f'  <Page imageFilename={quoteattr(image_name)} imageWidth="{w}" imageHeight="{h}">',
           f'    <TextRegion id="{pid}_r0" type="paragraph">',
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
