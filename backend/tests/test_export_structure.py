"""Integration tests for multi-region PAGE/ALTO XML exports, table exports, and pipeline hooks."""
from __future__ import annotations

import xml.etree.ElementTree as ET

from docdigitize import export, model, structure, tables


def _make_run(*, multi_region: bool, with_table: bool = False) -> dict:
    if multi_region:
        lines = [
            model.Line(id=0, box=(40, 20, 760, 60), quad=[[40, 20], [760, 20], [760, 60], [40, 60]]),
            model.Line(id=1, box=(40, 100, 360, 130), quad=[[40, 100], [360, 100], [360, 130], [40, 130]]),
            model.Line(id=2, box=(440, 100, 760, 130), quad=[[440, 100], [760, 100], [760, 130], [440, 130]]),
            model.Line(id=3, box=(40, 145, 360, 175), quad=[[40, 145], [360, 145], [360, 175], [40, 175]]),
            model.Line(id=4, box=(440, 145, 760, 175), quad=[[440, 145], [760, 145], [760, 175], [440, 175]]),
        ]
        ordered, ps = structure.order_lines(lines, 800, 600, page_index=0)
        struct_dict = structure.structure_to_dict(ps)
        texts = {0: "Title", 1: "Left one", 2: "Right one", 3: "Left two", 4: "Right two"}
        page_lines = []
        for idx, ln in enumerate(ordered):
            t = texts[ln.id]
            words = [
                {"text": w, "conf": 0.95, "votes": {"paddle": w}, "support": ["paddle"], "box": list(ln.box), "flagged": False}
                for w in t.split()
            ]
            page_lines.append({
                "id": ln.id,
                "box": list(ln.box),
                "quad": ln.quad,
                "text": t,
                "conf": 0.95,
                "hypotheses": {"paddle": {"text": t, "conf": 0.95}},
                "words": words,
                "region_id": ps.line_regions.get(ln.id),
                "reading_order": idx,
            })
    else:
        struct_dict = None
        page_lines = [{
            "id": 0,
            "box": [40, 20, 300, 60],
            "quad": [[40, 20], [300, 20], [300, 60], [40, 60]],
            "text": "Single line",
            "conf": 0.98,
            "hypotheses": {"paddle": {"text": "Single line", "conf": 0.98}},
            "words": [
                {"text": "Single", "conf": 0.98, "votes": {"paddle": "Single"}, "support": ["paddle"], "box": [40, 20, 160, 60], "flagged": False},
                {"text": "line", "conf": 0.98, "votes": {"paddle": "line"}, "support": ["paddle"], "box": [170, 20, 300, 60], "flagged": False},
            ],
        }]

    page = {
        "index": 0,
        "width": 800,
        "height": 600,
        "skew_deg": 0.0,
        "detector": "test",
        "timings_ms": {},
        "images": {},
        "lines": page_lines,
    }
    if struct_dict is not None:
        page["structure"] = struct_dict
    if with_table:
        tbl = tables.Table(
            id="t0",
            box=(40, 200, 440, 320),
            rows=2,
            cols=2,
            cells=[
                tables.TableCell(id="t0_r0_c0", row=0, col=0, box=(40, 200, 240, 260), text="Name"),
                tables.TableCell(id="t0_r0_c1", row=0, col=1, box=(240, 200, 440, 260), text="Score"),
                tables.TableCell(id="t0_r1_c0", row=1, col=0, box=(40, 260, 240, 320), text="Alice"),
                tables.TableCell(id="t0_r1_c1", row=1, col=1, box=(240, 260, 440, 320), text="98"),
            ],
            kind="bordered",
            confidence=0.9,
            supported=True,
        )
        page["tables"] = [tables.table_to_dict(tbl)]

    return {
        "id": "0123456789ab",
        "version": "3.1.0",
        "created_at": "2026-12-22T00:00:00",
        "source": {"name": "sample.png", "kind": "upload", "sample_id": None, "pages": 1},
        "engines_used": ["paddle"],
        "summary": {"lines": len(page_lines), "words": 5, "flagged": 0, "mean_conf": 0.95, "seconds": 0.1},
        "pages": [page],
        "review": None,
        "correction": None,
    }


def test_single_region_exports_remain_compatible():
    run = _make_run(multi_region=False)
    alto = export.to_alto(run)
    alto_root = ET.fromstring(alto)
    blocks = alto_root.findall(".//{http://www.loc.gov/standards/alto/ns-v4#}TextBlock")
    assert len(blocks) == 1
    assert blocks[0].attrib["ID"] == "p0_b0"

    page_xml = export.to_page_xml(run, run["pages"][0], "sample.png")
    page_root = ET.fromstring(page_xml)
    ns = {"p": export.PAGE_NS}
    assert page_root.find(".//p:ReadingOrder", ns) is None
    assert len(page_root.findall(".//p:TextRegion", ns)) == 1


def test_multi_region_page_xml_and_alto_emit_reading_order_and_blocks():
    run = _make_run(multi_region=True)
    alto_root = ET.fromstring(export.to_alto(run))
    blocks = alto_root.findall(".//{http://www.loc.gov/standards/alto/ns-v4#}TextBlock")
    assert len(blocks) >= 3

    page_root = ET.fromstring(export.to_page_xml(run, run["pages"][0], "sample.png"))
    ns = {"p": export.PAGE_NS}
    ro_refs = page_root.findall(".//p:ReadingOrder/p:OrderedGroup/p:RegionRefIndexed", ns)
    regions = page_root.findall(".//p:TextRegion", ns)
    assert len(ro_refs) == len(regions) >= 3
    assert [r.attrib["index"] for r in ro_refs] == [str(i) for i in range(len(ro_refs))]


def test_markdown_and_csv_table_export():
    run = _make_run(multi_region=False, with_table=True)
    md = export.to_markdown(run)
    assert "| Name | Score |" in md
    assert "| Alice | 98 |" in md

    csv_text = export.to_tables_csv(run)
    assert csv_text.strip() == "Name,Score\nAlice,98"


def test_export_edge_cases_xml_and_table_sanitization():
    run = _make_run(multi_region=True, with_table=True)
    # Duplicate reading_order ref and missing-id region must not produce duplicate xs:IDs or crash.
    struct = run["pages"][0]["structure"]
    first_rid = struct["reading_order"][0]["region_id"]
    struct["reading_order"].append({"region_id": first_rid, "index": 99})
    struct["regions"].append({"region_type": "paragraph", "box": [10, 10, 5, 5], "line_ids": []})
    # Inverted region box must not emit negative WIDTH/HEIGHT in ALTO.
    struct["regions"][0]["box"] = [100, 100, 20, 20]

    alto_root = ET.fromstring(export.to_alto(run))
    for blk in alto_root.findall(".//{http://www.loc.gov/standards/alto/ns-v4#}TextBlock"):
        if "WIDTH" in blk.attrib:
            assert int(blk.attrib["WIDTH"]) >= 0
            assert int(blk.attrib["HEIGHT"]) >= 0

    page_root = ET.fromstring(export.to_page_xml(run, run["pages"][0], "sample.png"))
    ns = {"p": export.PAGE_NS}
    refs = [el.attrib["regionRef"] for el in page_root.findall(".//p:RegionRefIndexed", ns)]
    assert len(refs) == len(set(refs))

    # All-empty regions must not emit an empty <OrderedGroup>.
    empty_run = _make_run(multi_region=True)
    empty_run["pages"][0]["lines"] = []
    empty_root = ET.fromstring(export.to_page_xml(empty_run, empty_run["pages"][0], "sample.png"))
    assert empty_root.find(".//p:ReadingOrder", ns) is None

    # Table cell text=None, bare \r, pipes, and empty unsupported table comment.
    run["pages"][0]["tables"] = [
        {"rows": 1, "cols": 2, "supported": True, "cells": [
            {"row": 0, "col": 0, "text": None},
            {"row": 0, "col": 1, "text": "a\rb|c"},
        ]},
        {"rows": 0, "cols": 0, "supported": False, "warnings": ["bad grid"], "cells": []},
    ]
    md = export.to_markdown(run)
    assert "None" not in md
    assert r"|  | a b\|c |" in md
    assert "<!-- unsupported table structure: bad grid -->" in md
    assert export.to_tables_csv(run).strip() == ',"a\rb|c"'
