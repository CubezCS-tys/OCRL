"""Tables and pictures: score the parser's two outputs on the recent set against hand labels of grids and figures.

Labels: out/labeller/recent_gridfig/PAGE.json (made by looking at each page picture; 42 pages, every table and figure on
them). Parses: out/recent/DOC/{json,plain}/master.json (GPU version, with Azure's lines / reading the page itself).

Azure lines are the ruler, as scripts/e2e_judged.py does it: each Azure line (out/labeller/recent_inputs/PAGE/lines.json,
thousandths of the page) is given to the parser line whose box holds its centre (0.02 inch slack, the smallest such box).

Figures
  found       a parsed picture (a block's "picture" entry, kind not formula, or a page-level "pictures" box) whose box has
              intersection-over-union >= 0.5 with the labelled picture box (one-to-one, best IoU first)
  IoU         of the best-overlapping parsed picture (0 when none overlaps)
  kind        labelled photo vs parser "photograph"; every other labelled kind vs parser "drawing"
  caption     the labelled caption lines all sit in one block typed figure_caption (the master has no figure->caption link,
              so "attached" can only mean typed as a figure caption, and next to the figure in reading order)
  invented    parsed pictures overlapping no labelled figure (IoU < 0.1 with every one, optional ones included)
  labels      text inside the picture: which parsed block type each label line went to
  Figures marked "optional" (decoration: banner photo, faint emblem) count neither as missed nor as invented.

Tables
  whole       one parsed table block holds >= 95% of the labelled cell lines, no other table block holds any, and it holds
              no Azure line from outside the labelled table (captions and notes apart)
  shape       parsed rows on this page (plus one for a repeated header) and columns equal the labelled ones
  cells       share of labelled cells with lines whose lines all land in one parsed cell at the labelled (row, col) after one
              consistent offset (the most common (d_row, d_col) over cells; it absorbs an added or dropped header row);
              cells_exact also asks the parsed cell to hold no line of another labelled cell
  direction   the parser's reading direction of the table equals the label's (when it differs, its columns are mirrored
              before cells are compared, so a wrong direction is counted once, here)
  spans       labelled cells spanning several rows/columns whose parsed cell has the same rowspan and colspan;
              extra spans: parsed spanning cells where the label has a single cell
  caption     the table's "caption" block holds all labelled caption lines

    uv run python scripts/gridfig_score.py            # prints the summary, writes out/recent/gridfig_scores.json
    uv run python scripts/gridfig_score.py --html     # also adds/refreshes the section in out/recent/report.html
"""
from __future__ import annotations

import argparse, html, json, re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "out/labeller"
REC = ROOT / "out/recent"
MODES = ("json", "plain")
SLACK = 0.02  # inch
IOU_FOUND = 0.5
FIG_TEXT = {"figure", "figure_caption", "noise"}


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def inter(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def area(a) -> float:
    return max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])


def thou(box, W, H):
    return (box[0] / W * 1000, box[1] / H * 1000, box[2] / W * 1000, box[3] / H * 1000)


def parsed_lines(master: dict, number: int):
    """Every parser line on the page: raw box (inches), box in thousandths, block index."""
    pg = next(p for p in master["pages"] if p["number"] == number)
    W, H = pg["width"], pg["height"]
    out = []
    for bi, b in enumerate(master["blocks"]):
        for part in b["parts"]:
            if part["page"] == number:
                for bx in part["line_boxes"]:
                    out.append({"raw": tuple(bx), "box": thou(bx, W, H), "block": bi})
    return out, pg, 1000 * SLACK / W, 1000 * SLACK / H


def assign(lines: list[dict], ours: list[dict], sx: float, sy: float) -> dict:
    got = {}
    for ln in lines:
        x0, y0, x1, y1 = ln["box"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        hits = [o for o in ours if o["box"][0] - sx <= cx <= o["box"][2] + sx and o["box"][1] - sy <= cy <= o["box"][3] + sy]
        if hits:
            got[ln["id"]] = min(hits, key=lambda o: (o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1]))
    return got


def grid_cells(table: dict, number: int):
    """Parsed cells on this page: list of (row, col, rowspan, colspan, set of raw line boxes); row 0 = header if any.
    Also the number of rows that have a cell on this page and the repeated-header line boxes."""
    rows = ([table["header"]] if table.get("header") else []) + table.get("rows", [])
    cells, rows_here = [], set()
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            if isinstance(cell, dict):
                if cell.get("page", number) == number:
                    cells.append((r, c, cell.get("rowspan", 1), cell.get("colspan", 1), {tuple(b) for b in cell.get("lines", [])}))
                    rows_here.add(r)
    rep = {tuple(b) for b in table.get("repeated_header_lines", [])}
    return cells, rows_here, rep


def score_page(page: str, lab: dict, master: dict) -> dict:
    number = int(page.rsplit("_p", 1)[1])
    lines = json.loads((LAB / "recent_inputs" / page / "lines.json").read_text(encoding="utf-8"))
    ours, pg, sx, sy = parsed_lines(master, number)
    at = assign(lines, ours, sx, sy)
    blocks = master["blocks"]
    btype = lambda i: blocks[at[i]["block"]]["type"] if i in at else "lost"
    W, H = pg["width"], pg["height"]
    res = {"figures": [], "tables": [], "invented": []}

    # ---------------------------------------------------------------- figures
    pics = []  # (box thousandths, kind, block index or None)
    for bi, b in enumerate(blocks):
        for p in b.get("picture", []):
            if p["page"] == number and p.get("kind") != "formula":
                pics.append((thou(p["box"], W, H), p.get("kind"), bi))
    for pb in pg.get("pictures", []):
        t = thou(pb, W, H)
        if not any(iou(t, q[0]) > 0.95 for q in pics):
            pics.append((t, "page picture", None))
    figs = lab["figures"]
    pairs = sorted(((iou(f["box"], q[0]), i, j) for i, f in enumerate(figs) for j, q in enumerate(pics)), reverse=True)
    match, used = {}, set()
    for v, i, j in pairs:
        if v >= IOU_FOUND and i not in match and j not in used:
            match[i] = j; used.add(j)
    for i, f in enumerate(figs):
        best = max((iou(f["box"], q[0]) for q in pics), default=0.0)
        j = match.get(i)
        e = {"box": f["box"], "kind": f["kind"], "optional": bool(f.get("optional")), "found": j is not None, "iou": round(best, 3)}
        if j is not None:
            q = pics[j]
            e["parsed_kind"] = q[1]; e["parsed_box"] = [round(v) for v in q[0]]
            want = "photograph" if f["kind"] == "photo" else "drawing"
            e["kind_ok"] = q[1] == want if q[1] in ("photograph", "drawing") else None
            e["block"] = blocks[q[2]]["id"] if q[2] is not None else None
        cap = f["caption"]
        if cap:
            cb = {at[c]["block"] for c in cap if c in at}
            e["caption_ok"] = len(cb) == 1 and all(c in at for c in cap) and blocks[next(iter(cb))]["type"] in ("figure_caption", "caption")
            e["caption_got"] = sorted({btype(c) for c in cap})
        e["labels"] = dict(Counter("in picture" if i in at and blocks[at[i]["block"]].get("picture") else btype(i) for i in f["labels"]))
        res["figures"].append(e)
    for j, q in enumerate(pics):
        if j in used:
            continue
        inside = [k for k, f in enumerate(figs) if inter(q[0], f["box"]) >= 0.5 * area(q[0])]
        if inside:  # a piece of a labelled picture (the picture cut in several)
            res["figures"][inside[0]].setdefault("pieces", []).append([round(v) for v in q[0]])
        elif all(iou(q[0], f["box"]) < 0.1 for f in figs):
            res["invented"].append({"box": [round(v) for v in q[0]], "kind": q[1], "block": blocks[q[2]]["id"] if q[2] is not None else None})
    for f in res["figures"]:
        if f.get("pieces"):
            ps = f["pieces"] + ([f["parsed_box"]] if f.get("parsed_box") else [])
            u = (min(b[0] for b in ps), min(b[1] for b in ps), max(b[2] for b in ps), max(b[3] for b in ps))
            f["pieces_iou"] = round(iou(u, f["box"]), 3)

    # ---------------------------------------------------------------- tables
    tblocks = [bi for bi, b in enumerate(blocks) if b["type"] == "table" and b.get("table")]
    for t in lab["tables"]:
        cell_lines = [i for c in t["cells"] for i in c["lines"]]
        own = set(cell_lines) | set(t["caption"]) | set(t.get("note_lines", []))
        n = len(cell_lines)
        land = Counter(at[i]["block"] for i in cell_lines if i in at and at[i]["block"] in tblocks)
        e = {"box": t["box"], "rows": t["rows"], "cols": t["cols"], "cells_with_lines": sum(1 for c in t["cells"] if c["lines"]),
             "lines": n, "caption": t["caption"], "spans": sum(1 for c in t["cells"] if c["lines"] and (c["rowspan"] > 1 or c["colspan"] > 1))}
        if not land:
            e.update(found=False, whole=False, where=dict(Counter(btype(i) for i in cell_lines)))
            res["tables"].append(e); continue
        main = land.most_common(1)[0][0]
        mb = blocks[main]
        cover = land[main] / n
        others = [blocks[b]["id"] for b in land if b != main]
        outside = sorted(l["id"] for l in lines if l["id"] in at and at[l["id"]]["block"] == main and l["id"] not in own)
        e.update(found=True, block=mb["id"], cover=round(cover, 3), split_into=1 + len(others), extra_lines=len(outside),
                 extra_ids=outside[:12], whole=cover >= 0.95 and not others and not outside,
                 where_not=dict(Counter(btype(i) for i in cell_lines if not (i in at and at[i]["block"] == main))))
        tab = mb["table"]
        cells, rows_here, rep = grid_cells(tab, number)
        e["direction_ok"] = tab.get("direction") == t["direction"]
        if not e["direction_ok"] and tab.get("columns"):
            # the parser read the columns the other way: compare places on the page, not reading positions
            nc = tab["columns"]
            cells = [(r, nc - c - cs, rs, cs, bx) for (r, c, rs, cs, bx) in cells]
        e["parsed_rows"] = len(rows_here) + (1 if rep & {o["raw"] for o in ours if o["block"] == main} else 0)
        e["parsed_cols"] = tab.get("columns")
        e["shape_ok"] = e["parsed_rows"] == t["rows"] and e["parsed_cols"] == t["cols"]
        e["parsed_header"] = bool(tab.get("header"))
        e["direction"] = tab.get("direction")
        # where each labelled cell's lines went
        box_cell = {}
        for k, (r, c, rs, cs, bx) in enumerate(cells):
            for b in bx:
                box_cell[b] = k
        rmin = min(rows_here) if rows_here else 0
        landed = []  # (label cell, parsed cell index or 'rep' or None)
        for c in t["cells"]:
            if not c["lines"]:
                continue
            ks = set()
            for i in c["lines"]:
                if i in at and at[i]["block"] == main:
                    raw = at[i]["raw"]
                    ks.add(box_cell.get(raw, "rep" if raw in rep else None))
                else:
                    ks.add(None)
            landed.append((c, ks.pop() if len(ks) == 1 else None))
        offs = Counter()
        for c, k in landed:
            if isinstance(k, int):
                r, cc = cells[k][0] - rmin, cells[k][1]
                offs[(r - c["row"], cc - c["col"])] += 1
        off = offs.most_common(1)[0][0] if offs else (0, 0)
        ok = exact = 0
        lab_of = {i: id(c) for c in t["cells"] for i in c["lines"]}
        span_tot = span_ok = 0
        wrong = []
        for c, k in landed:
            good = False
            if k == "rep":
                good = c["row"] == 0
            elif isinstance(k, int):
                r, cc, rs, cs, bx = cells[k]
                good = (r - rmin - off[0], cc - off[1]) == (c["row"], c["col"])
            if good:
                ok += 1
                if isinstance(k, int):
                    held = {i for i in lab_of if i in at and at[i]["raw"] in cells[k][4]}
                    exact += held <= set(c["lines"])
                else:
                    exact += 1
            else:
                wrong.append((c["row"], c["col"]))
            if c["rowspan"] > 1 or c["colspan"] > 1:
                span_tot += 1
                if isinstance(k, int) and good and (cells[k][2], cells[k][3]) == (c["rowspan"], c["colspan"]):
                    span_ok += 1
        single = {(c["row"], c["col"]) for c in t["cells"] if c["rowspan"] == 1 and c["colspan"] == 1}
        extra_spans = sum(1 for (r, cc, rs, cs, bx) in cells if (rs > 1 or cs > 1) and (r - rmin - off[0], cc - off[1]) in single)
        e.update(offset=list(off), cells_ok=ok, cells_exact=exact, cells_scored=len(landed), cells_wrong=wrong[:15],
                 spans=span_tot, spans_ok=span_ok, extra_spans=extra_spans)
        if t["caption"]:
            cid = tab.get("caption")
            cb = next((b for b in blocks if b["id"] == cid), None)
            got = {i for i in t["caption"] if i in at and cb is not None and blocks[at[i]["block"]] is cb}
            e["caption_ok"] = cb is not None and got == set(t["caption"])
            e["caption_types"] = sorted({btype(i) for i in t["caption"]})
        res["tables"].append(e)
    return res


def run() -> dict:
    out = {"pages": {}, "modes": {}}
    for f in sorted((LAB / "recent_gridfig").glob("*.json")):
        page = f.stem
        lab = json.loads(f.read_text(encoding="utf-8"))
        doc = page.rsplit("_p", 1)[0]
        out["pages"][page] = {m: score_page(page, lab, json.loads((REC / doc / m / "master.json").read_text(encoding="utf-8"))) for m in MODES}
    for m in MODES:
        out["modes"][m] = totals([p[m] for p in out["pages"].values()])
    return out


def totals(pages: list[dict]) -> dict:
    c = Counter()
    for p in pages:
        for f in p["figures"]:
            if f["optional"]:
                c["fig_optional"] += 1; c["fig_optional_found"] += f["found"]; continue
            grp = "logo" if f["kind"] == "logo" else "content"
            c["fig"] += 1; c[f"fig_{grp}"] += 1
            if f["found"]:
                c["fig_found"] += 1; c[f"fig_{grp}_found"] += 1; c["iou_sum"] += f["iou"]
                if f.get("kind_ok") is not None:
                    c["kind_n"] += 1; c["kind_ok"] += f["kind_ok"]
            if "caption_ok" in f:
                c["cap_n"] += 1; c["cap_ok"] += f["caption_ok"]
            for k, v in f["labels"].items():
                c["lab_" + k] += v; c["lab_n"] += v
        c["invented"] += len(p["invented"])
        for t in p["tables"]:
            c["tab"] += 1
            c["tab_found"] += t["found"]; c["tab_whole"] += t["whole"]
            if t["found"]:
                c["tab_shape"] += t["shape_ok"]
                c["cells_ok"] += t["cells_ok"]; c["cells_exact"] += t["cells_exact"]
                c["spans"] += t["spans"]; c["spans_ok"] += t["spans_ok"]; c["extra_spans"] += t["extra_spans"]
                c["tab_split"] += t["split_into"] > 1; c["tab_merged"] += t["extra_lines"] > 0; c["tab_dir"] += t["direction_ok"]
            else:
                c["spans"] += t["spans"]
            c["cells"] += t["cells_with_lines"]
            if "caption_ok" in t:
                c["tcap_n"] += 1; c["tcap_ok"] += t["caption_ok"]
    return dict(c)


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "-"


def summary(res: dict) -> str:
    L = []
    for m in MODES:
        c = Counter(res["modes"][m])
        L.append(f"== {m}")
        L.append(f"figures: found {c['fig_found']}/{c['fig']} ({pct(c['fig_found'], c['fig'])}); content figures {c['fig_content_found']}/{c['fig_content']}, "
                 f"logos {c['fig_logo_found']}/{c['fig_logo']}; mean IoU when found {c['iou_sum'] / c['fig_found'] if c['fig_found'] else 0:.2f}; "
                 f"kind right {c['kind_ok']}/{c['kind_n']}; caption typed right {c['cap_ok']}/{c['cap_n']}; invented {c['invented']}; "
                 f"optional found {c['fig_optional_found']}/{c['fig_optional']}")
        L.append("  label lines inside pictures went to: " + ", ".join(f"{k[4:]} {v}" for k, v in sorted(c.items()) if k.startswith("lab_") and k != "lab_n"))
        L.append(f"tables: found {c['tab_found']}/{c['tab']}, whole {c['tab_whole']}/{c['tab']} (split {c['tab_split']}, merged with outside lines {c['tab_merged']}); "
                 f"shape right {c['tab_shape']}/{c['tab']}; cells right {c['cells_ok']}/{c['cells']} ({pct(c['cells_ok'], c['cells'])}), "
                 f"exact {c['cells_exact']}/{c['cells']}; direction right {c['tab_dir']}/{c['tab']}; spans {c['spans_ok']}/{c['spans']}, extra spans {c['extra_spans']}; captions {c['tcap_ok']}/{c['tcap_n']}")
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ report section
START, END = "<!-- gridfig:start -->", "<!-- gridfig:end -->"


def section(res: dict) -> str:
    e = html.escape
    tot = {m: Counter(res["modes"][m]) for m in MODES}

    def row(name, f, note=""):
        return f"<tr><td>{name}</td><td class=n>{f(tot['json'])}</td><td class=n>{f(tot['plain'])}</td><td class=muted>{note}</td></tr>"
    rows = [
        row("Figures found (IoU &ge; 0.5)", lambda c: f"{c['fig_found']}/{c['fig']}", "all labelled figures, decoration apart"),
        row("&nbsp;&nbsp;content figures (charts, diagrams, photos)", lambda c: f"{c['fig_content_found']}/{c['fig_content']}"),
        row("&nbsp;&nbsp;logos and badges", lambda c: f"{c['fig_logo_found']}/{c['fig_logo']}"),
        row("Mean box IoU when found", lambda c: f"{c['iou_sum'] / c['fig_found']:.2f}" if c['fig_found'] else "-"),
        row("Kind right (photo / drawing)", lambda c: f"{c['kind_ok']}/{c['kind_n']}"),
        row("Figure captions typed as figure caption", lambda c: f"{c['cap_ok']}/{c['cap_n']}", "the master has no figure-to-caption link"),
        row("Invented pictures", lambda c: f"{c['invented']}", "on these 42 pages, no labelled figure there"),
        row("Label text inside pictures kept in the picture or typed figure", lambda c: f"{c['lab_in picture'] + c['lab_figure']}/{c['lab_n']}"),
        row("&nbsp;&nbsp;made into paragraphs, headings, tables, lists", lambda c: str(sum(v for k, v in c.items() if k[4:] in ('paragraph', 'heading', 'table', 'list_item', 'other', 'title', 'author', 'abstract')))),
        row("Tables found as one block, nothing else in it", lambda c: f"{c['tab_whole']}/{c['tab']}"),
        row("Grid shape right (rows and columns)", lambda c: f"{c['tab_shape']}/{c['tab']}"),
        row("Cells right (same row and column)", lambda c: f"{c['cells_ok']}/{c['cells']} ({pct(c['cells_ok'], c['cells'])})", "after one consistent offset per table"),
        row("Reading direction right", lambda c: f"{c['tab_dir']}/{c['tab']}"),
        row("Spanning cells right", lambda c: f"{c['spans_ok']}/{c['spans']}", ""),
        row("Spans the parser added", lambda c: f"{c['extra_spans']}"),
        row("Table captions attached", lambda c: f"{c['tcap_ok']}/{c['tcap_n']}"),
    ]
    items = []
    for page, pm in res["pages"].items():
        doc, n = page.rsplit("_p", 1)
        links = f'<a href="{doc}/json/view.html#s{n}">with JSON</a> <a href="{doc}/plain/view.html#s{n}">without</a>'
        for k, (fj, fp) in enumerate(zip(pm["json"]["figures"], pm["plain"]["figures"])):
            def fcell(f):
                if not f["found"]:
                    s = "missed" + (f" (best IoU {f['iou']:.2f})" if f["iou"] else "")
                    if f.get("pieces"):
                        s += f"; cut in {len(f['pieces'])} pieces (together IoU {f['pieces_iou']:.2f})"
                    if f["labels"]:
                        s += "; its text: " + ", ".join(f"{v} {e(k)}" for k, v in sorted(f["labels"].items(), key=lambda kv: -kv[1]))
                    return s
                s = f"found, IoU {f['iou']:.2f}, {e(str(f.get('parsed_kind')))}"
                if "caption_ok" in f:
                    s += ", caption " + ("ok" if f["caption_ok"] else "not typed")
                return s
            kind = fj["kind"] + (" (decoration)" if fj["optional"] else "")
            items.append(f"<tr><td>{page}</td><td>figure {k + 1}: {kind}</td><td>{fcell(fj)}</td><td>{fcell(fp)}</td><td>{links}</td></tr>")
        for k, (tj, tp) in enumerate(zip(pm["json"]["tables"], pm["plain"]["tables"])):
            def tcell(t):
                if not t["found"]:
                    return "not found as a table"
                s = ("whole" if t["whole"] else f"not whole (cover {100 * t['cover']:.0f}%, {t['split_into']} block(s), {t['extra_lines']} outside lines)")
                s += f"; {t['parsed_rows']}x{t['parsed_cols']}" + (" ok" if t["shape_ok"] else "")
                if not t["direction_ok"]:
                    s += f"; read {t['direction']}"
                s += f"; cells {t['cells_ok']}/{t['cells_scored']}"
                if t["spans"]:
                    s += f"; spans {t['spans_ok']}/{t['spans']}"
                if t["extra_spans"]:
                    s += f"; +{t['extra_spans']} spans"
                if "caption_ok" in t:
                    s += "; caption " + ("ok" if t["caption_ok"] else "missing")
                return s
            items.append(f"<tr><td>{page}</td><td>table {k + 1}: {tj['rows']}x{tj['cols']}</td><td>{tcell(tj)}</td><td>{tcell(tp)}</td><td>{links}</td></tr>")
        for m in MODES:
            for inv in pm[m]["invented"]:
                items.append(f"<tr><td>{page}</td><td class=muted>invented picture ({m})</td><td>{'box ' + str(inv['box']) if m == 'json' else ''}</td>"
                             f"<td>{'box ' + str(inv['box']) if m == 'plain' else ''}</td><td>{links}</td></tr>")
    return (f"{START}<h2>Tables and pictures</h2>"
            "<p class=muted>Every table and figure on the 42 pages of this set that hold one, labelled by Claude looking at each page picture "
            "(grid: rows, columns, each cell's Azure lines, spans; figure: picture box, kind, caption). Not checked by a person. "
            "Scored by scripts/gridfig_score.py; labels in out/labeller/recent_gridfig/. A figure is found when a parsed picture box overlaps "
            "the labelled one with intersection-over-union 0.5 or more.</p>"
            "<div class=wrap><table><tr><th>measure</th><th>with JSON</th><th>without</th><th></th></tr>" + "".join(rows) + "</table></div>"
            "<h3>Per item</h3><div class=wrap><table><tr><th>page</th><th>item</th><th>with JSON</th><th>without</th><th>viewers</th></tr>"
            + "".join(items) + f"</table></div>{END}")


def write_html(res: dict) -> None:
    p = REC / "report.html"
    s = p.read_text(encoding="utf-8")
    sec = section(res)
    if START in s:
        s = re.sub(re.escape(START) + ".*?" + re.escape(END), lambda _: sec, s, flags=re.S)
    else:
        s = s.replace("<h2>Per document</h2>", sec + "<h2>Per document</h2>", 1)
    p.write_text(s, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", action="store_true", help="add or refresh the section in out/recent/report.html")
    a = ap.parse_args()
    res = run()
    (REC / "gridfig_scores.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(summary(res))
    if a.html:
        write_html(res)
        print("section written to", REC / "report.html")


if __name__ == "__main__":
    main()
