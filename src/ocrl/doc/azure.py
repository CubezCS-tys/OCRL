"""Lines from Azure's OCR (prebuilt-read JSON) in place of our own line finding and reading.

The upload page (scripts/serve.py) takes a document's Azure JSON beside its PDF: each page's lines (box from the
polygon, text, Azure's reading order) become the page's lines, and the rest of the parse runs as usual on them.
Boxes are turned into page pixels the way scripts/check_pages.py and scripts/labeller_inputs.py do it: polygon in
the page's unit (inches), scaled by the page drawn by its crop box. A JSON that does not fit the PDF is refused,
never mixed with our own lines.
"""
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from .parse import PageInfo, TextLine, finish_page

TOL = 0.03  # inch, or 1% of the side if larger: how far Azure's page size may be from the PDF's crop box


def load(raw: bytes) -> dict:
    """The analyzeResult of an Azure JSON (either the whole response or analyzeResult alone)."""
    try:
        az = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError("The second file is not a JSON file.")
    az = az.get("analyzeResult", az) if isinstance(az, dict) else None
    if not isinstance(az, dict) or not isinstance(az.get("pages"), list):
        raise ValueError("The JSON file is not Azure OCR output: it has no list of pages.")
    return az


def pdf_sizes(pdf: Path) -> list[tuple[float, float]]:
    """Each page's crop box as it is drawn (turned by the page's rotation), in inches."""
    out = subprocess.run(["pdfinfo", "-box", "-f", "1", "-l", "100000", str(pdf)], capture_output=True, text=True, timeout=120).stdout
    crop = {int(n): (float(x1) - float(x0), float(y1) - float(y0))
            for n, x0, y0, x1, y1 in re.findall(r"Page\s+(\d+)\s+CropBox:\s+([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)", out)}
    rot = {int(n): int(r) for n, r in re.findall(r"Page\s+(\d+)\s+rot:\s+(\d+)", out)}
    sizes = []
    for n in sorted(crop):
        w, h = crop[n]
        if rot.get(n, 0) % 180 == 90:
            w, h = h, w
        sizes.append((w / 72, h / 72))
    return sizes


def check(az: dict, sizes: list[tuple[float, float]], first: int, last: int) -> str | None:
    """Why this JSON cannot stand for the PDF's pages (None when it can): page count, sizes, lines missing."""
    pages = az["pages"]
    if len(pages) != len(sizes):
        return (f"The JSON does not belong to this PDF: it has {len(pages)} pages and the PDF has {len(sizes)}. "
                "Nothing was parsed.")
    by_no = {p.get("pageNumber"): p for p in pages}
    for n in range(first, last + 1):
        p = by_no.get(n)
        if p is None:
            return f"The JSON has no page {n}. Nothing was parsed."
        if p.get("unit") != "inch" or not p.get("width") or not p.get("height"):
            return f"Page {n} of the JSON is not measured in inches (unit {p.get('unit')!r}); only Azure's PDF output is taken. Nothing was parsed."
        w, h = sizes[n - 1]
        if abs(p["width"] - w) > max(TOL, 0.01 * w) or abs(p["height"] - h) > max(TOL, 0.01 * h):
            return (f"The JSON does not belong to this PDF: page {n} is {p['width']:.2f} x {p['height']:.2f} inches in the JSON "
                    f"and {w:.2f} x {h:.2f} inches in the PDF. Nothing was parsed.")
        if not isinstance(p.get("lines"), list):
            return f"Page {n} of the JSON has no lines (Azure gave no text for it), so it cannot be parsed from the JSON. Nothing was parsed."
    return None


def lines_px(page: dict, width: int, height: int) -> list[tuple[int, int, int, int, str]]:
    """Azure's lines of one page in its own order: (x0, y0, x1, y1) in pixels of the page drawn width x height, text."""
    sx, sy = width / page["width"], height / page["height"]
    out = []
    for l in page["lines"]:
        q = l.get("polygon") or []
        if len(q) < 4 or not str(l.get("content", "")).strip():
            continue
        x0, y0, x1, y1 = min(q[0::2]), min(q[1::2]), max(q[0::2]), max(q[1::2])
        box = (max(0, int(x0 * sx)), max(0, int(y0 * sy)), min(width, int(np.ceil(x1 * sx))), min(height, int(np.ceil(y1 * sy))))
        if box[2] > box[0] and box[3] > box[1]:
            out.append((*box, l["content"]))
    return out


def reader(az: dict):
    """A `read` for doc.parse.parse: page number -> that page's Azure lines on the drawn page, one region."""
    by_no = {p["pageNumber"]: p for p in az["pages"]}

    def read(gray: np.ndarray, number: int) -> PageInfo:
        page = by_no[number]
        H, W = gray.shape[:2]
        if abs(W / page["width"] - H / page["height"]) > 0.02 * W / page["width"]:
            raise ValueError(f"page {number} was drawn {W} x {H} pixels, which does not fit the JSON's {page['width']} x {page['height']} inches")
        lines = []
        for i, (x0, y0, x1, y1, text) in enumerate(lines_px(page, W, H)):
            h = y1 - y0
            lines.append(TextLine(number, 0, x0, y0, x1, y1, int(y1 - 0.25 * h), 0.5 * h, text, len(text.replace(" ", "")), i))
        return finish_page(gray, number, lines, [(0, 0, W, H)], [])

    return read
