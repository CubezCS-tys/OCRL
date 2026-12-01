"""Our master JSON (src/ocrl/doc/parse.py to_master) turned into what each KITAB-Bench task expects.

KITAB-Bench: github.com/mbzuai-oryx/KITAB-Bench, data under /home/yassine/data/kitab (kept out of git).
Each function takes a master dict and returns the prediction in the shape the benchmark's own scorer reads:

    to_markdown(master)          PDF-to-Markdown (pdfs-eval, MARS): Markdown text, tables as HTML <table>
    split_markdown(md)           the (text, [tables]) pair pdfs-eval stores as "pred"
    table_html(block)            table recognition, HTML half (tables-eval, TEDS)
    table_csv(block)             table recognition, CSV half (tables-eval, Jaccard on cells)
    main_table(master)           the table block that best stands for a one-table image
    to_lines(master, scale)      line detection + recognition (lines-eval): {"width","height","lines":[{bbox,text,conf}]}
    to_layout(master)            layout (layout-eval): normalised boxes in the 11 DocLayNet classes
    page_text(master)            image-to-text (ocr-eval): the page's text in reading order

Notes that matter for the score (read from the benchmark's code, 2026-12-01):
  * pdfs-eval: chrF is taken over the Markdown with the tables cut out, after Arabic normalisation; Markdown
    marks (#, -, **) are characters like any other, so we write them the way the labels do: "# " running head
    and title, "## "/"### " headings, "- " list items, page numbers left out (the labels leave them out).
  * TEDS: only <td> carries text; <th> counts as a node but its text is ignored. Header cells are <th> as in
    the labels. Cells go in DOM order, which for an Arabic (rtl) table is right to left.
  * CSV/Jaccard: the first CSV row becomes column names and cells must match exactly; column order does not
    matter, row order does.
  * Our layout has no confidence: every box gets 1.0 (mAP then has a single operating point).
"""
from __future__ import annotations

import csv
import html
import io
import re

# our 27 block types -> the 11 classes KITAB's layout scripts score in (layout-eval UNIFIED_LABELS; BCE and
# DocLayNet ground truth are both mapped into these). None: not a layout region (left out).
LAYOUT_CLASS = {
    "paragraph": "Text", "heading": "Section-header", "list_item": "List-item", "table": "Table",
    "table_caption": "Caption", "figure_caption": "Caption", "reference": "List-item", "footnote": "Footnote",
    "running_head": "Page-header", "running_foot": "Page-footer", "page_number": "Page-footer", "noise": None,
    "title": "Title", "section_label": "Section-header", "author": "Text", "supervisor": "Text",
    "affiliation": "Text", "degree_statement": "Text", "standfirst": "Text", "abstract": "Text",
    "keywords": "Text", "figure": "Picture", "pull_quote": "Text", "equation": "Formula", "verse": "Text",
    "handwriting": "Text", "other": "Text",
}
UNIFIED_LABELS = {"Caption": 0, "Footnote": 1, "Formula": 2, "List-item": 3, "Page-footer": 4, "Page-header": 5,
                  "Picture": 6, "Section-header": 7, "Table": 8, "Text": 9, "Title": 10}

_ARABIC = re.compile(r"[؀-ۿ]")
_LATIN = re.compile(r"[A-Za-z]")


# ---------------------------------------------------------------- tables

def _real_cells(row: list) -> list[dict]:
    """The cells that start in this row: markers ('^' covered from above, '<' covered from the left) and empty
    places (None) are not cells; an empty place becomes an empty cell so the column count holds."""
    out = []
    for c in row:
        if c is None:
            out.append({"text": ""})
        elif isinstance(c, dict):
            out.append(c)
    return out


def _is_rtl(t: dict, want: str) -> bool:
    if want == "rtl":
        return True
    if want == "ltr":
        return False
    if want == "master":
        return t.get("direction") == "rtl"
    # auto: the master's direction unless the table's text is mostly Arabic (the benchmark's tables all are)
    txt = " ".join(c.get("text", "") for r in [t.get("header", [])] + t.get("rows", []) for c in r if isinstance(c, dict))
    return t.get("direction") == "rtl" or len(_ARABIC.findall(txt)) > len(_LATIN.findall(txt))


def _ordered(row: list, t: dict, rtl: bool) -> list[dict]:
    cells = _real_cells(row)
    # the master writes a row in the table's own reading order; DOM order for an rtl table is right to left
    if rtl != (t.get("direction") == "rtl"):
        cells = cells[::-1]
    return cells


def table_html(block: dict, direction: str = "auto") -> str:
    """A table block as one HTML <table>: <thead> with <th> header cells, <tbody> rows of <td>, rowspan/colspan
    kept. direction: 'auto' (default), 'rtl', 'ltr' or 'master'."""
    t = block.get("table")
    if not t:
        return ""
    rtl = _is_rtl(t, direction)

    def cell(c, tag):
        a = "".join(f' {k}="{c[k]}"' for k in ("rowspan", "colspan") if c.get(k, 1) > 1)
        return f"<{tag}{a}>{html.escape(c.get('text', ''), quote=False)}</{tag}>"

    parts = ["<table>"]
    if t.get("header"):
        parts.append("<thead><tr>" + "".join(cell(c, "th") for c in _ordered(t["header"], t, rtl)) + "</tr></thead>")
    parts.append("<tbody>")
    for r in t.get("rows", []):
        parts.append("<tr>" + "".join(cell(c, "td") for c in _ordered(r, t, rtl)) + "</tr>")
    parts.append("</tbody></table>")
    return "".join(parts)


def _grid_text(t: dict, rtl_dom: bool) -> list[list[str]]:
    """The table as a full grid of strings (a spanned cell's text in its first place, '' in the places it covers),
    in the benchmark's column order: the CSV ground truth lists columns in reading order (right to left)."""
    rows = ([t["header"]] if t.get("header") else []) + t.get("rows", [])
    out = []
    for r in rows:
        line = ["" if not isinstance(c, dict) else c.get("text", "") for c in r]
        if rtl_dom != (t.get("direction") == "rtl"):
            line = line[::-1]
        out.append(line)
    return out


def table_csv(block: dict, direction: str = "auto") -> str:
    t = block.get("table")
    if not t:
        return ""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    for line in _grid_text(t, _is_rtl(t, direction)):
        w.writerow(line)
    return buf.getvalue().rstrip("\n")


def main_table(master: dict) -> dict | None:
    """For an image of one table: the table block covering the most cells (None when no table was found).
    A table the parser cut in two on one page is not joined here: that is counted as the parser's error."""
    best, n = None, -1
    for b in master.get("blocks", []):
        if b.get("type") == "table" and b.get("table"):
            k = sum(isinstance(c, dict) for r in b["table"].get("rows", []) for c in r) + len(b["table"].get("header", []))
            if k > n:
                best, n = b, k
    return best


# ---------------------------------------------------------------- Markdown

def _md_block(b: dict, keep_aside: bool, heads_as_heading: bool) -> str | None:
    t, text = b.get("type"), (b.get("text") or "").strip()
    if t == "table":
        return table_html(b) or None
    if t in ("noise", "page_number"):
        return None
    if t in ("running_head", "running_foot"):
        if not keep_aside:
            return None
        return ("# " + text) if (heads_as_heading and t == "running_head") else text
    if t == "figure":
        return None  # a picture: its labels are not running text (the labels write nothing or <image>)
    if t == "equation":
        if b.get("latex"):
            return "$$\n" + b["latex"] + "\n$$"
        return text or None
    if not text:
        return None
    if t == "title":
        return "# " + text
    if t in ("heading", "section_label", "figure_caption", "table_caption"):
        return "## " + text  # the KITAB labels write figure and table captions as '##' headings too
    if t in ("list_item", "reference"):
        return "- " + text
    return text


def to_markdown(master: dict, keep_aside: bool = True, heads_as_heading: bool = True) -> str:
    """The whole document as Markdown in the master's block order (which is reading order, page by page, the
    asides where they stand). keep_aside: write running heads and feet (the KITAB labels mostly do, the head as
    a '#' heading); page numbers and noise are always left out."""
    out = []
    for b in master.get("blocks", []):
        s = _md_block(b, keep_aside, heads_as_heading)
        if s:
            out.append(s)
    return "\n\n".join(out) + "\n"


_TABLE = re.compile(r"<table[\s\S]*?</table>", re.IGNORECASE)


def split_markdown(md: str) -> tuple[str, list[str]]:
    """As pdfs-eval does it: the text with the tables cut out, and the tables."""
    return _TABLE.sub("", md), _TABLE.findall(md)


def page_text(master: dict) -> str:
    """Everything read, in block order, one block a line (image-to-text task: crops of text, no structure)."""
    out = []
    for b in master.get("blocks", []):
        if b.get("type") == "table" and b.get("table"):
            out += [" ".join(c.get("text", "") for c in _real_cells(r)) for r in [b["table"].get("header", [])] + b["table"].get("rows", [])]
        elif b.get("text"):
            out.append(b["text"])
    return "\n".join(x for x in out if x.strip())


# ---------------------------------------------------------------- lines and layout

def _check_upright(master: dict) -> None:
    turned = [p["number"] for p in master.get("pages", []) if p.get("turned")]
    if turned:
        raise ValueError(f"pages {turned} were turned by the parser; their boxes are not on the original image")


def to_lines(master: dict, dpi: int = 300, scale: float = 1.0, page: int | None = None) -> dict:
    """Every line the parser read, as lines-eval wants it: boxes in pixels of the ORIGINAL benchmark image.
    The master is in inches at `dpi`; the runner enlarged the image `scale` times before parsing, so a box in
    original pixels is inch * dpi / scale."""
    _check_upright(master)
    pages = master.get("pages", [])
    page = page if page is not None else (pages[0]["number"] if pages else 1)
    k = dpi / scale
    lines = []
    for b in master.get("blocks", []):
        for part in b.get("parts", []):
            if part.get("page") != page:
                continue
            for box, text in zip(part.get("line_boxes", []), part.get("line_texts", [])):
                lines.append({"bbox": [round(v * k, 1) for v in box], "text": text or "", "conf": 1.0})
    pg = next((p for p in pages if p["number"] == page), {"width": 0, "height": 0})
    return {"width": round(pg["width"] * k), "height": round(pg["height"] * k), "lines": lines}


def to_layout(master: dict, page: int | None = None, merge: bool = False) -> list[dict]:
    """Layout regions of one page: [{"bbox": [x0,y0,x1,y1] normalised 0-1, "label": DocLayNet class,
    "label_id": UNIFIED_LABELS id, "confidence": 1.0, "type": our type}]. One box per region of a block (a
    paragraph running over two columns gives two boxes, as the layout labels do). merge: join runs of
    paragraphs into one box as BCE-Arabic's labels draw them (merge_runs)."""
    _check_upright(master)
    pages = {p["number"]: p for p in master.get("pages", [])}
    page = page if page is not None else (min(pages) if pages else 1)
    W, H = pages[page]["width"], pages[page]["height"]
    out = []
    for b in master.get("blocks", []):
        cls = LAYOUT_CLASS.get(b.get("type"), "Text")
        if cls is None:
            continue
        for part in b.get("parts", []):
            if part.get("page") != page:
                continue
            for x0, y0, x1, y1 in part.get("regions", []):
                out.append({"bbox": [x0 / W, y0 / H, x1 / W, y1 / H], "label": cls, "label_id": UNIFIED_LABELS[cls],
                            "confidence": 1.0, "type": b.get("type")})
    return merge_runs(out) if merge else out


def merge_runs(regions: list[dict], gap: float = 0.03, overlap: float = 0.5) -> list[dict]:
    """BCE-Arabic's layout labels draw one box round a whole run of paragraphs (all the body text of a column, all
    the footnotes): consecutive regions (reading order) of the same class are joined when the next starts within
    `gap` (fraction of page height) below the last and they share at least `overlap` of the narrower width."""
    out: list[dict] = []
    for r in regions:
        if out and out[-1]["label"] == r["label"] and r["label"] in ("Text", "Footnote", "List-item"):
            a, b = out[-1]["bbox"], r["bbox"]
            shared = min(a[2], b[2]) - max(a[0], b[0])
            if b[1] - a[3] <= gap and b[1] >= a[1] - gap and shared >= overlap * min(a[2] - a[0], b[2] - b[0]):
                out[-1] = dict(out[-1], bbox=[min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])])
                continue
        out.append(dict(r))
    return out
