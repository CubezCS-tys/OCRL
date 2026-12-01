"""Turn Nuqta's per-page readings (variants.py output, copied back from the machine) into the results files
scripts/kitab/score.py reads, with the ground truth taken from OUR results files for the same idx, so both systems are
scored against byte-identical references.

    python -I scripts/nuqta/finalize.py --runs out/nuqta/runs
writes out/nuqta/runs/<task>/results/<name>_<variant>.json (variant raw | lib), and for tables
<name>_<variant>_html.json / _csv.json. Then, for example:
    /home/yassine/data/kitab/venv/bin/python -I scripts/kitab/score.py --task pdfs --model nuqta_4b_raw \
        --results out/nuqta/runs/pdfs/results

Clean-up applied to Nuqta's Markdown (and only this):
  * a document's pages are joined with a blank line (ours: blocks joined with a blank line)
  * Markdown pipe tables, if any, become HTML <table> (first row <th> in <thead>, as our tables are written); the count
    is printed. HTML tables are left exactly as the model wrote them.
  * text and tables are split with the same regex as ours (convert.split_markdown).
Table recognition: the table with the most cells in the reading stands for the image (ours: convert.main_table); the
CSV half is that table as a grid, a spanned cell's text in its first place and '' where it spans (ours: the same).
"""
from __future__ import annotations

import argparse
import csv
import html
import io
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/kitab"))
import convert  # noqa: E402

OURS = ROOT / "out/kitab/runs"

_PIPE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_PIPE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def pipe_tables_to_html(md: str) -> tuple[str, int]:
    lines, out, i, n = md.split("\n"), [], 0, 0
    while i < len(lines):
        if _PIPE_ROW.match(lines[i]) and i + 1 < len(lines) and _PIPE_SEP.match(lines[i + 1]):
            block = [lines[i]]
            j = i + 2
            while j < len(lines) and _PIPE_ROW.match(lines[j]):
                block.append(lines[j])
                j += 1

            def cells(ln):
                return [html.escape(c.strip(), quote=False) for c in ln.strip().strip("|").split("|")]
            h = "<thead><tr>" + "".join(f"<th>{c}</th>" for c in cells(block[0])) + "</tr></thead>"
            b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in cells(r)) + "</tr>" for r in block[1:])
            out.append(f"<table>{h}<tbody>{b}</tbody></table>")
            n += 1
            i = j
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out), n


class _Grid(HTMLParser):
    """An HTML table as rows of (text, rowspan, colspan)."""

    def __init__(self):
        super().__init__()
        self.rows, self.cell, self.depth = [], None, 0

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.depth += 1
        if self.depth != 1:
            return
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            a = dict(attrs)
            if not self.rows:
                self.rows.append([])

            def num(v):
                try:
                    return max(1, int(v))
                except (TypeError, ValueError):
                    return 1
            self.cell = [[], num(a.get("rowspan")), num(a.get("colspan"))]
        elif tag == "br" and self.cell is not None:
            self.cell[0].append(" ")

    def handle_endtag(self, tag):
        if tag == "table":
            self.depth -= 1
        if tag in ("td", "th") and self.cell is not None and self.depth == 1:
            self.rows[-1].append((" ".join("".join(self.cell[0]).split()), self.cell[1], self.cell[2]))
            self.cell = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell[0].append(data)


def table_grid(t: str) -> list[list[str]]:
    p = _Grid()
    p.feed(t)
    grid, pend = [], {}  # pend[(r, c)] = '' for places covered by a rowspan from above
    for r, row in enumerate(p.rows):
        line, c = [], 0
        for text, rs, cs in row:
            while (r, c) in pend:
                line.append(pend.pop((r, c)))
                c += 1
            for k in range(cs):
                line.append(text if k == 0 else "")
                for d in range(1, rs):
                    pend[(r + d, c + k)] = ""
            c += cs
        while (r, c) in pend:
            line.append(pend.pop((r, c)))
            c += 1
        grid.append(line)
    return grid


def n_cells(t: str) -> int:
    return len(re.findall(r"<t[dh]\b", t, re.I))


def to_csv(grid) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    for line in grid:
        w.writerow(line)
    return buf.getvalue().rstrip("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "out/nuqta/runs"))
    a = ap.parse_args()
    runs = Path(a.runs)
    for pf in sorted(runs.glob("*/nuqta_*.pages.jsonl")):
        task, name = pf.parent.name, pf.name[: -len(".pages.jsonl")]
        if task == "fresh":  # scored by fresh.py against Azure
            continue
        pages = {}
        for line in pf.open(encoding="utf-8"):
            r = json.loads(line)
            pages.setdefault(r["idx"], {})[r["page"]] = r
        res = runs / task / "results"
        res.mkdir(exist_ok=True)
        for var in ("raw", "lib"):
            docs, pipes, errs, missing = {}, 0, 0, 0
            for idx, pg in pages.items():
                npg = next(iter(pg.values()))["pages"]
                parts = []
                for p in range(npg):
                    if p not in pg or pg[p].get("error"):
                        errs += 1
                        continue
                    parts.append(pg[p][var])
                md, k = pipe_tables_to_html("\n\n".join(parts))
                pipes += k
                docs[idx] = md
            if task == "tables":
                for half in ("html", "csv"):
                    ours = json.loads((OURS / "tables/results" / f"ocrl_gpu_{half}.json").read_text(encoding="utf-8"))
                    lst = []
                    for o in ours:
                        md = docs.get(o["idx"])
                        missing += md is None
                        tabs = convert.split_markdown(md or "")[1]
                        best = max(tabs, key=n_cells) if tabs else ""
                        pred = (best if half == "html" else to_csv(table_grid(best))) if best else ""
                        lst.append({"idx": o["idx"], "gt": o["gt"], "pred": pred, "type": o["type"]})
                    (res / f"{name}_{var}_{half}.json").write_text(json.dumps(lst, ensure_ascii=False, indent=1), encoding="utf-8")
                    print(f"{task} {name}_{var}_{half}: {len(lst)} samples, no table in {sum(1 for d in lst if not d['pred'])}")
            else:
                ours = json.loads((OURS / task / "results/ocrl_gpu.json").read_text(encoding="utf-8"))
                lst = []
                for o in ours:
                    md = docs.get(o["idx"])
                    missing += md is None
                    text, tables = convert.split_markdown(md or "")
                    lst.append({"idx": o["idx"], "gt": o["gt"], "pred": {"text": text, "tables": tables}})
                (res / f"{name}_{var}.json").write_text(json.dumps(lst, ensure_ascii=False, indent=1), encoding="utf-8")
                if task.startswith("misraj"):  # Nuqta's own scorer wants {"id","ref","hyp"} (run on the machine only)
                    gtmd = {}
                    for f in (OURS / task).glob("ocrl_gpu.records*.jsonl"):
                        for line in f.open(encoding="utf-8"):
                            r = json.loads(line)
                            gtmd[r["idx"]] = r["gt_markdown"]
                    (runs / "theirs").mkdir(exist_ok=True)
                    with (runs / "theirs" / f"{task}_{name}_{var}.jsonl").open("w", encoding="utf-8") as fh:
                        for o in ours:
                            fh.write(json.dumps({"id": str(o["idx"]), "ref": gtmd[o["idx"]], "hyp": docs.get(o["idx"], "")}, ensure_ascii=False) + "\n")
                print(f"{task} {name}_{var}: {len(lst)} samples")
            print(f"   pipe tables converted {pipes}, failed pages {errs}, samples missing {missing}")


if __name__ == "__main__":
    main()
