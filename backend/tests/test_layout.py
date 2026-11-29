from docdigitize.layout import group_lines


def seg(x0, y0, x1, y1, text=""):
    return {"box": (x0, y0, x1, y1), "quad": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "text": text,
            "score": 0.9, "words": []}


def test_SC_001_02_side_by_side_pieces_on_one_baseline_become_one_line():
    lines = group_lines([seg(400, 105, 900, 160, "emerger from the"), seg(0, 100, 380, 158, "to the next red-eyed"),
                         seg(0, 10, 800, 70, "The doorman turned")])
    assert [[s["text"] for s in line.segments] for line in lines] == [
        ["The doorman turned"], ["to the next red-eyed", "emerger from the"]]
    assert lines[1].box == (0, 100, 900, 160)


def test_SC_001_02_a_wide_gap_is_a_column_break():
    lines = group_lines([seg(0, 0, 200, 40, "left"), seg(1000, 0, 1200, 40, "right")])
    assert len(lines) == 2


def test_SC_001_02_reading_order_is_top_to_bottom():
    lines = group_lines([seg(0, 300, 100, 340, "c"), seg(0, 0, 100, 40, "a"), seg(0, 150, 100, 190, "b")])
    assert [line.segments[0]["text"] for line in lines] == ["a", "b", "c"]
    assert [line.id for line in lines] == [0, 1, 2]
