"""Lines from the owner's Azure OCR JSON in place of our own (doc/azure.py, the upload page's second file)."""
import json

import numpy as np

from ocrl.doc import azure
from ocrl.doc.parse import Block, to_master
from ocrl.doc.viewer import write_viewer

W_IN, H_IN = 6.0, 9.0


def _json(pages=1, w=W_IN, h=H_IN, lines=True) -> bytes:
    pg = [{"pageNumber": i + 1, "width": w, "height": h, "unit": "inch", "angle": 0.0,
           **({"lines": [{"content": "سطر أول", "polygon": [1, 1, 5, 1, 5, 1.5, 1, 1.5]},
                         {"content": "second line", "polygon": [1, 2, 4, 2, 4, 2.4, 1, 2.4]}]} if lines else {})}
          for i in range(pages)]
    return json.dumps({"analyzeResult": {"pages": pg}}).encode()


def test_check_refuses_what_does_not_fit():
    sizes = [(W_IN, H_IN), (W_IN, H_IN)]
    assert azure.check(azure.load(_json(2)), sizes, 1, 2) is None
    assert "the PDF has 2" in azure.check(azure.load(_json(1)), sizes, 1, 1)                 # page count
    assert "inches" in azure.check(azure.load(_json(2, w=8.5)), sizes, 1, 1)           # page size
    assert "no lines" in azure.check(azure.load(_json(2, lines=False)), sizes, 1, 1)   # no lines for a page
    assert azure.check(azure.load(_json(2, w=W_IN + 0.02)), sizes, 1, 2) is None       # within the tolerance
    try:
        azure.load(b"%PDF-1.4 not json")
        assert False
    except ValueError as e:
        assert "not a JSON" in str(e)


def test_reader_gives_azure_lines_in_page_pixels_and_viewer_says_so(tmp_path):
    az = azure.load(_json(1))
    gray = np.full((int(H_IN * 100), int(W_IN * 100)), 255, np.uint8)  # drawn at 100 dpi
    p = azure.reader(az)(gray, 1)
    assert [(l.x0, l.y0, l.x1, l.y1, l.text) for l in p.lines] == [(100, 100, 500, 150, "سطر أول"), (100, 200, 400, 240, "second line")]
    assert [l.order for l in p.lines] == [0, 1] and len(p.lines[0].ink) == 3
    m = to_master("doc", [p], [Block(p.lines, "paragraph", order=1, id="b0")], 100, "x", "the structure model")
    m["made_by"].update(lines="azure")
    write_viewer(m, [gray], tmp_path / "v.html", 100, 1.0)
    assert "Lines and text: Azure's OCR (from the JSON you uploaded)</b>; structure: the structure model" in (tmp_path / "v.html").read_text(encoding="utf-8")
