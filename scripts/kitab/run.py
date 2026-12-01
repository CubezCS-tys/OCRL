"""Run the parser (GPU version) on KITAB-Bench samples and write predictions in the benchmark's own result format.

NOT YET RUN on a GPU (written 2026-12-01 without one). On the GPU machine, with vLLM serving the Qwen adapter
as scripts/gpu/platform.sh does, from the repo root:

    uv run --with pyarrow --with beautifulsoup4 python scripts/kitab/run.py --task tables --limit 100 \
        --typer "qwen:http://127.0.0.1:$QPORT+out/structure_v2.pt+out/structure_v3.pt"
    # $QPORT: the vLLM port scripts/gpu/platform.sh chose (it is not fixed); the --typer default below is a guess
    uv run --with pyarrow python scripts/kitab/run.py --task lines
    uv run --with pyarrow python scripts/kitab/run.py --task pdfs          # the 33 KITAB PDFs (in the repo)
    uv run --with pyarrow python scripts/kitab/run.py --task misraj_kitab  # the same pages, labels corrected by Misraj
    uv run --with pyarrow python scripts/kitab/run.py --task misraj_dococr --limit 100
    uv run --with pyarrow python scripts/kitab/run.py --task bcelayout --limit 300
    uv run --with pyarrow python scripts/kitab/run.py --task ocr --subsets hindawi,patsocr,synthesizear,historicalbooks,arabicocr

then score with scripts/kitab/score.py (its own small venv, see there). Every sample's master JSON is kept under
<out>/<task>/masters/ so the conversion can be redone without the GPU. Re-running resumes (done samples skipped).
A sample that fails is written with an empty prediction and its error, and counted at the end: nothing silent.

Images are enlarged before parsing so body text is about the size the parser was trained on (300 dpi scans);
--scale auto measures the ink, or give a number. Boxes are mapped back to the original image for scoring.
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import tempfile
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent))
import convert  # noqa: E402

DATA = Path("/home/yassine/data/kitab")
HF = DATA / "hf"
REPO = DATA / "repo"
# printed subsets of the image-to-text task; handwriting (khatt, adab, muharaf, onlinekhatt, khattparagraph),
# historical manuscripts and scene text (evarest) are listed but not what this parser was built for
OCR_SUBSETS = ["hindawi", "patsocr", "synthesizear", "historicalbooks", "arabicocr", "isippt",
               "historyar", "khatt", "adab", "muharaf", "onlinekhatt", "khattparagraph", "evarest"]
ANSWER_COL = {"patsocr": "answer", "historicalbooks": "answer", "khattparagraph": "answer"}
# a first guess of how much each set must be enlarged (overridden by --scale)
SCALE = {"tables": 2.0, "lines": 1.5, "bcelayout": "auto", "ocr": "auto", "misraj_kitab": "auto", "misraj_dococr": "auto"}
TARGET_INK = 28.0  # median height in pixels of a letter's ink blob on our 300 dpi training pages (rough)


def rows(parquet_paths: list[Path], columns=None):
    """One sample at a time, a row group in memory at once (the laptop has 15 GB; the GPU box more, but still)."""
    import pyarrow.parquet as pq
    i = 0
    for p in parquet_paths:
        pf = pq.ParquetFile(p)
        for g in range(pf.metadata.num_row_groups):
            for r in pf.read_row_group(g, columns=columns).to_pylist():
                yield i, r
                i += 1


def gray(img_bytes: bytes) -> np.ndarray:
    a = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if a is None:
        from PIL import Image
        a = np.array(Image.open(io.BytesIO(img_bytes)).convert("L"))
    return a


def auto_scale(g: np.ndarray) -> float:
    """Enlargement that brings the median ink blob to TARGET_INK pixels high, kept within 1-4."""
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if bw.mean() > 127:  # light text on dark: Otsu took the background as ink
        bw = 255 - bw
    n, _, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    h = st[1:, cv2.CC_STAT_HEIGHT]
    h = h[(h >= 3) & (h < g.shape[0] / 4)]
    if len(h) < 5:
        return 1.0
    return float(np.clip(TARGET_INK / np.median(h), 1.0, 4.0))


def enlarge(g: np.ndarray, scale) -> tuple[np.ndarray, float]:
    s = auto_scale(g) if scale == "auto" else float(scale)
    if abs(s - 1) < 0.05:
        return g, 1.0
    return cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC), s


class Parser:
    def __init__(self, a):
        import torch
        from ocrl.pipeline import OCR
        from ocrl.structure.tag import Typer
        torch.set_num_threads(a.threads)
        self.ocr = OCR(a.ckpt, linefinder=a.lines, line_reader=a.reader)
        self.typer = Typer(a.typer) if a.typer else None
        self.reader_name = Path(a.reader).stem

    def __call__(self, doc_id: str, images: list[np.ndarray]) -> dict:
        from ocrl.doc.parse import parse, to_master
        infos, blocks = parse(self.ocr, images, 1, self.typer)
        how = self.typer.how() if hasattr(self.typer, "how") else ""
        return to_master(doc_id, infos, blocks, 300, self.reader_name, how)


def table_gt(r: dict):
    meta = eval(r["metadata"])  # the benchmark's own way (a Python-literal string)
    is_html = "HTML" in meta["_pipeline"]
    if is_html:
        from bs4 import BeautifulSoup
        return is_html, str(BeautifulSoup(r["code"], "html.parser").find("table")), meta["figure_type"]
    return is_html, r["data"], meta["figure_type"]


def samples(task: str, a):
    """(key, images (list of gray arrays), gt dict) for each sample of the task."""
    if task == "tables":
        for i, r in rows(sorted((HF / "tables/data").glob("*.parquet"))):
            is_html, gt, typ = table_gt(r)
            yield str(i), [gray(r["image"]["bytes"])], {"idx": i, "is_html": is_html, "gt": gt, "type": typ}
    elif task == "lines":
        for i, r in rows(sorted((HF / "ourslines/data").glob("*.parquet"))):
            yield str(i), [gray(r["image"]["bytes"])], {"idx": i, "gt": r["data"]}
    elif task == "bcelayout":
        for i, r in rows(sorted((HF / "bcelayout/data").glob("*.parquet"))):
            gt = {k: r[k] for k in ("width", "height", "region_types", "text_types", "normalized_bounding_boxes")}
            yield str(i), [gray(r["image"]["bytes"])], {"idx": i, "gt": gt}
    elif task == "ocr":
        for ds in a.subsets.split(","):
            col = ANSWER_COL.get(ds, "text")
            for i, r in rows(sorted((HF / ds / "data").glob("*.parquet"))):
                yield f"{ds}/{i}", [gray(r["image"]["bytes"])], {"idx": i, "ds": ds, "gt": r[col]}
    elif task == "pdfs":
        pdfs = sorted((REPO / "pdfs-eval/pdfs").glob("*.pdf"), key=lambda p: int(p.stem[3:]))
        for i, pdf in enumerate(pdfs):
            label = REPO / "pdfs-eval/labels" / (pdf.stem + ".md")
            gt_text, gt_tables = convert.split_markdown(label.read_text(encoding="utf-8"))
            with tempfile.TemporaryDirectory() as d:
                # as scripts/parse_doc.py draws a PDF: 300 dpi, crop box, grey
                subprocess.run(["pdftoppm", "-cropbox", "-r", "300", "-gray", "-png", str(pdf), f"{d}/p"], check=True)
                imgs = [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in sorted(Path(d).glob("p-*.png"), key=lambda f: int(f.stem.split("-")[-1]))]
            yield pdf.stem, imgs, {"idx": i, "file": pdf.name, "gt": {"text": gt_text, "tables": gt_tables}}
    elif task in ("misraj_kitab", "misraj_dococr"):
        name = {"misraj_kitab": "KITAB_pdf_to_markdown_reviewed", "misraj_dococr": "Misraj-DocOCR"}[task]
        for i, r in rows(sorted((DATA / "misraj" / name / "data").glob("*.parquet"))):
            gt_text, gt_tables = convert.split_markdown(r["markdown"])
            yield str(r.get("uuid") or i), [gray(r["image"]["bytes"])], {"idx": i, "gt": {"text": gt_text, "tables": gt_tables}, "gt_markdown": r["markdown"]}
    else:
        raise SystemExit(f"unknown task {task}")


def predict(task: str, master: dict, scale: float) -> dict:
    if task == "tables":
        b = convert.main_table(master)
        return {"html": convert.table_html(b) if b else "", "csv": convert.table_csv(b) if b else "", "found_table": b is not None}
    if task == "lines":
        return convert.to_lines(master, scale=scale)
    if task == "bcelayout":
        # both: one box per paragraph (ours) and runs joined (as BCE draws them); score.py --layout-variant picks
        return {"regions": convert.to_layout(master), "regions_merged": convert.to_layout(master, merge=True)}
    if task == "ocr":
        return {"text": convert.page_text(master)}
    # KITAB's own labels write the running head as a '#' heading; Misraj's corrected labels write it as plain text
    md = convert.to_markdown(master, heads_as_heading=(task == "pdfs"))
    text, tables = convert.split_markdown(md)
    return {"text": text, "tables": tables, "markdown": md}


def write_results(task: str, done: dict, out: Path, model: str):
    """The benchmark's own result files (results/<model>*.json), from the per-sample records."""
    res = out / task / "results"
    res.mkdir(parents=True, exist_ok=True)
    recs = sorted(done.values(), key=lambda r: (r.get("ds", ""), r["idx"]))
    if task == "tables":
        html = [{"idx": r["idx"], "gt": r["gt"], "pred": r["pred"].get("html", ""), "type": r["type"]} for r in recs if r["is_html"]]
        csv_ = [{"idx": r["idx"], "gt": r["gt"], "pred": r["pred"].get("csv", ""), "type": r["type"]} for r in recs if not r["is_html"]]
        (res / f"{model}_html.json").write_text(json.dumps(html, ensure_ascii=False, indent=1), encoding="utf-8")
        (res / f"{model}_csv.json").write_text(json.dumps(csv_, ensure_ascii=False, indent=1), encoding="utf-8")
    elif task == "ocr":
        by = {}
        for r in recs:
            by.setdefault(r["ds"], []).append({"idx": r["idx"], "gt": r["gt"], "pred": r["pred"].get("text", "")})
        for ds, lst in by.items():
            (res / f"{model}_{ds}.json").write_text(json.dumps(lst, ensure_ascii=False, indent=1), encoding="utf-8")
    elif task == "lines":
        lst = [{"idx": r["idx"], "gt": r["gt"], "pred": r["pred"] or {"width": 0, "height": 0, "lines": []}} for r in recs]
        (res / f"{model}.json").write_text(json.dumps(lst, ensure_ascii=False, indent=1), encoding="utf-8")
    elif task == "bcelayout":
        for v, key in (("", "regions"), ("_merged", "regions_merged")):
            lst = [{"idx": r["idx"], "gt": r["gt"], "pred": r["pred"].get(key, [])} for r in recs]
            (res / f"{model}{v}.json").write_text(json.dumps(lst, ensure_ascii=False, indent=1), encoding="utf-8")
    else:  # pdfs, misraj_*: {"idx","gt":{text,tables},"pred":{text,tables}}
        lst = [{"idx": r["idx"], "gt": r["gt"], "pred": {"text": r["pred"].get("text", ""), "tables": r["pred"].get("tables", [])}} for r in recs]
        (res / f"{model}.json").write_text(json.dumps(lst, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["tables", "lines", "bcelayout", "ocr", "pdfs", "misraj_kitab", "misraj_dococr"])
    ap.add_argument("--subsets", default="hindawi,patsocr,synthesizear,historicalbooks,arabicocr")
    ap.add_argument("--limit", type=int, default=0, help="first N samples only (0: all)")
    ap.add_argument("--every", type=int, default=1, help="take every k-th sample (a spread-out subset)")
    ap.add_argument("--scale", default="", help="enlargement before parsing: a number or 'auto' (default per task)")
    ap.add_argument("--out", default="/home/yassine/data/kitab/runs")
    ap.add_argument("--model", default="ocrl_gpu", help="the name results are filed under")
    ap.add_argument("--ckpt", default="out/recognizer_v3.pt")
    ap.add_argument("--reader", default="out/reader_v7.pt")
    ap.add_argument("--lines", default="out/linefinder.pt")
    ap.add_argument("--typer", default="qwen:http://127.0.0.1:8001+out/structure_v2.pt+out/structure_v3.pt",
                    help="as scripts/gpu/platform.sh passes it; 'out/structure_v2.pt+out/structure_v3.pt' for the laptop pair")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--shard", default="0/1", help="I/N: this process takes every N-th selected sample from the I-th;"
                    " records go to <model>.records.sI.jsonl and every records file of the model is read on resume")
    ap.add_argument("--keys", default="", help="a file of sample keys, one a line: only these")
    ap.add_argument("--reconvert", action="store_true", help="no parsing: redo predictions from the kept master files")
    a = ap.parse_args()

    out = Path(a.out)
    tdir = out / a.task
    (tdir / "masters").mkdir(parents=True, exist_ok=True)
    si, sn = (int(x) for x in a.shard.split("/"))
    only = set(Path(a.keys).read_text().split()) if a.keys else None
    rec_file = tdir / (f"{a.model}.records.jsonl" if sn == 1 else f"{a.model}.records.s{si}.jsonl")
    done = {}
    for f in sorted(tdir.glob(f"{a.model}.records*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["key"]] = r
    scale = a.scale or SCALE.get(a.task, "auto")
    if a.task == "pdfs":
        scale = 1.0  # drawn at 300 dpi already
    parser = None if a.reconvert else Parser(a)
    n = fails = 0
    t0 = time.time()
    with rec_file.open("a", encoding="utf-8") as fh:
        for k, (key, images, gt) in enumerate(samples(a.task, a)):
            if k % a.every:
                continue
            if a.limit and n >= a.limit:
                break
            n += 1
            if (n - 1) % sn != si:
                continue
            if only and key not in only:
                continue
            mfile = tdir / "masters" / (key.replace("/", "__") + ".json")
            if a.reconvert:
                if not mfile.exists() or key not in done:
                    continue
                m = json.loads(mfile.read_text(encoding="utf-8"))
                try:
                    done[key]["pred"] = predict(a.task, m, done[key]["scale"])
                except Exception as e:  # e.g. a page the parser turned: no boxes on the original image
                    done[key]["pred"], done[key]["error"] = {}, f"{type(e).__name__}: {e}"
                continue
            if key in done:
                continue
            rec = dict(gt, key=key, pred={}, error="", secs=0.0, scale=1.0)
            try:
                big = [enlarge(g, scale) for g in images]
                s = big[0][1]
                t = time.time()
                m = parser(key.replace("/", "_"), [b for b, _ in big])
                rec["secs"] = round(time.time() - t, 2)
                rec["scale"] = s
                rec["pages"] = len(images)
                mfile.write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
                rec["pred"] = predict(a.task, m, s)
            except Exception as e:  # counted and kept, not hidden
                rec["error"] = f"{type(e).__name__}: {e}"
                (tdir / "errors.log").open("a").write(f"--- {key}\n{traceback.format_exc()}\n")
                fails += 1
            done[key] = rec
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if n % 10 == 0:
                print(f"{n} samples, {fails} failed, {(time.time() - t0) / n:.1f} s a sample", flush=True)
    write_results(a.task, done, out, a.model)
    secs = [r["secs"] for r in done.values() if r.get("secs")]
    pages = sum(r.get("pages", 1) for r in done.values() if r.get("secs"))
    errs = sum(1 for r in done.values() if r.get("error"))
    print(f"{a.task}: {len(done)} samples, {errs} failed, {sum(secs) / max(pages, 1):.2f} s a page parsing; results in {tdir / 'results'}")
    if a.task == "tables":
        miss = sum(1 for r in done.values() if r["pred"] and not r["pred"].get("found_table"))
        print(f"  no table found in {miss} of {len(done)} table images (scored as empty)")


if __name__ == "__main__":
    main()
