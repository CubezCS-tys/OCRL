"""Score result files written by scripts/kitab/run.py with KITAB-Bench's own metric code, plus two fixes.

Runs in the benchmark's small venv (no torch needed except for the mAP numbers):

    /home/yassine/data/kitab/venv/bin/python -I scripts/kitab/score.py --task tables --model ocrl_gpu
    # mAP for lines/layout needs torchmetrics + pycocotools:
    uv run --with torchmetrics --with pycocotools --with pandas --with beautifulsoup4 --with lxml --with apted \
        --with distance --with sacrebleu --with python-Levenshtein python scripts/kitab/score.py --task lines

The metric functions are loaded from the benchmark's repository (/home/yassine/data/kitab/repo) so the numbers
are theirs. Two places where their scripts do not do what the paper says are fixed here, and both numbers are
printed where they differ:
  * tables-eval/teds_metric.py teds_from_json() ignores its path and always reads
    results/img2tabletesseract_html.json; here the right file is read.
  * lines-eval/metric.py computes the recognition CER/WER on the first page only (`if d['idx'] != 0: continue`);
    here it is printed for page 0 (as theirs) and for all pages.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import importlib.util
import json
import re
import sys
from pathlib import Path

REPO = Path("/home/yassine/data/kitab/repo")
RUNS = Path("/home/yassine/data/kitab/runs")


@contextlib.contextmanager
def _in(dirname: str):
    d = str(REPO / dirname)
    sys.path.insert(0, d)
    try:
        yield
    finally:
        sys.path.remove(d)
        for m in ("teds_metric", "parallel", "df_metric", "metrics", "metrics_utils"):
            sys.modules.pop(m, None)


def _load(dirname: str, module: str):
    with _in(dirname):
        spec = importlib.util.spec_from_file_location(f"kitab_{dirname}_{module}".replace("-", "_"), REPO / dirname / f"{module}.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m


def avg(xs):
    return sum(xs) / len(xs) if xs else float("nan")


# ------------------------------------------------------------------ tables (TEDS on HTML, Jaccard on CSV)

def score_tables(res: Path, model: str, jobs: int):
    out = {}
    html_f, csv_f = res / f"{model}_html.json", res / f"{model}_csv.json"
    if html_f.exists():
        tm = _load("tables-eval", "teds_metric")
        data = json.loads(html_f.read_text(encoding="utf-8"))
        teds = tm.TEDS(n_jobs=jobs)
        pred = [tm.aug_html(d["pred"].replace("html\n", "")) for d in data]
        true = [tm.aug_html(d["gt"]) for d in data]
        s = teds.batch_evaluate(pred, true, [d["idx"] for d in data])
        out["teds_html"] = 100 * avg(list(s.values()))
        out["teds_html_n"] = len(data)
        out["teds_html_empty_pred"] = sum(1 for d in data if not d["pred"])
        by = {}
        for d in data:
            by.setdefault(d["type"], []).append(s[d["idx"]])
        out["teds_html_by_type"] = {k: round(100 * avg(v), 1) for k, v in sorted(by.items())}
    if csv_f.exists():
        dm = _load("tables-eval", "df_metric")
        data = json.loads(csv_f.read_text(encoding="utf-8"))
        tot, failed = 0.0, 0
        for d in data:
            try:
                tot += dm.compare_dataframes(dm.safe_to_df(d["gt"]), dm.safe_to_df(d["pred"]))
            except Exception:
                failed += 1  # theirs: counted as 0 (or skipped for "No columns to parse"); here always 0
        out["jaccard_csv"] = 100 * tot / max(len(data), 1)
        out["jaccard_csv_n"] = len(data)
        out["jaccard_csv_unparsed"] = failed
    return out


# ------------------------------------------------------------------ PDF to Markdown (MARS = (chrF + TEDS)/2)

def score_markdown(res: Path, model: str, jobs: int):
    pm = _load("pdfs-eval", "metrics")
    data = json.loads((res / f"{model}.json").read_text(encoding="utf-8"))
    from sacrebleu import corpus_chrf
    teds = pm.TEDS(n_jobs=jobs)
    preds, gts, table_scores = [], [], []
    for s in data:
        preds.append(pm.preprocess_arabic_text(s["pred"]["text"]))
        gts.append(pm.preprocess_arabic_text(s["gt"]["text"]))
        gt_t, pr_t = s["gt"]["tables"], s["pred"]["tables"]
        if not gt_t:
            continue  # as theirs: a document without a table does not enter the table average
        best = {i: 0.0 for i in range(len(gt_t))}
        for i, g in enumerate(gt_t):
            for p in pr_t:
                sc = teds.evaluate(pm.aug_html(pm.preprocess_arabic_text(p)), pm.aug_html(pm.preprocess_arabic_text(g)))
                best[i] = max(best[i], sc)
        table_scores.append(avg(list(best.values())))
    chrf = corpus_chrf(preds, [gts]).score
    tab = 100 * avg(table_scores)
    return {"chrf_text": chrf, "teds_tables": tab, "mars": (chrf + tab) / 2, "docs": len(data), "docs_with_tables": len(table_scores)}


# ------------------------------------------------------------------ image to text (CER/WER per subset, then the mean)

def _word_edit(a, b):
    # Levenshtein over word lists (python-Levenshtein accepts sequences of hashables in recent versions)
    import Levenshtein
    return Levenshtein.distance(a, b)


def score_ocr(res: Path, model: str):
    # same preprocessing as ocr-eval/metrics.py; CER/WER as torchmetrics computes them (total edits / total
    # reference characters or words, over a subset), then the plain mean over subsets as their main() does
    from sacrebleu import corpus_chrf
    pre = _preprocess
    out, cers, wers, chrfs = {}, [], [], []
    for f in sorted(res.glob(f"{model}_*.json")):
        ds = f.stem.split("_")[-1]
        data = json.loads(f.read_text(encoding="utf-8"))
        pairs = [(pre(d["gt"]).strip(), pre(d["pred"] or "").strip()) for d in data]
        import Levenshtein
        ce = sum(Levenshtein.distance(g, p) for g, p in pairs); cn = sum(len(g) for g, _ in pairs)
        we = sum(_word_edit(g.split(), p.split()) for g, p in pairs); wn = sum(len(g.split()) for g, _ in pairs)
        chrf = corpus_chrf([p for _, p in pairs], [[g for g, _ in pairs]]).score
        out[ds] = {"cer": round(ce / max(cn, 1), 3), "wer": round(we / max(wn, 1), 3), "chrf": round(chrf, 2), "n": len(data)}
        cers.append(ce / max(cn, 1)); wers.append(we / max(wn, 1)); chrfs.append(chrf)
    out["mean_over_subsets"] = {"cer": avg(cers), "wer": avg(wers), "chrf": avg(chrfs)}
    return out


def _preprocess(text: str) -> str:
    text = text.replace("\n", " ").replace("\t", " ")
    text = re.sub(r'[ً-ٰٟ]', '', text)
    text = re.sub('[إأٱآا]', 'ا', text)
    text = text.replace('ة', 'ه').replace('ى', 'ي')
    text = re.sub(r'(ـ+)|\s+', lambda m: ' ' if m.group(0).isspace() else '', text).strip()
    return ' '.join(text.split())


# ------------------------------------------------------------------ lines (detection mAP, recognition CER)

def score_lines(res: Path, model: str):
    lm_src = (REPO / "lines-eval/metric.py").read_text(encoding="utf-8")
    # their helpers without the module's top-level torch/nltk imports
    ns: dict = {"re": re}
    for name in ("preprocess_arabic_text", "area", "intersection", "merge_bboxes", "post_process", "get_iou", "match_lines"):
        m = re.search(rf"^def {name}\(.*?(?=^def |\Z)", lm_src, re.S | re.M)
        exec(m.group(0), ns)
    import Levenshtein
    data = json.loads((res / f"{model}.json").read_text(encoding="utf-8"))
    first = {"e": 0, "n": 0, "we": 0, "wn": 0}
    allp = {"e": 0, "n": 0, "we": 0, "wn": 0}
    unmatched_gt = 0
    for d in data:
        gt = ast.literal_eval(d["gt"]) if isinstance(d["gt"], str) else d["gt"]
        gt_lines = [{"bbox": [b["bbox"]["x1"], b["bbox"]["y1"], b["bbox"]["x2"], b["bbox"]["y2"]], "text": b["text"], "class": b["class"]} for b in gt]
        preds = [dict(l) for l in d["pred"]["lines"]]
        if not preds:
            unmatched_gt += len(gt_lines)
            for g in gt_lines:  # nothing read: every line is all deletions (theirs would crash or skip)
                t = ns["preprocess_arabic_text"](g["text"]).strip()
                for acc in ([allp, first] if d["idx"] == 0 else [allp]):
                    acc["e"] += len(t); acc["n"] += len(t); acc["we"] += len(t.split()); acc["wn"] += len(t.split())
            continue
        preds = ns["post_process"](preds, gt_lines)
        preds = ns["match_lines"](preds, gt_lines)
        for p in preds:
            if p["index"] < 0:
                continue
            g = ns["preprocess_arabic_text"](gt_lines[p["index"]]["text"]).strip()
            t = ns["preprocess_arabic_text"](p["text"]).strip()
            for acc in ([allp, first] if d["idx"] == 0 else [allp]):
                acc["e"] += Levenshtein.distance(g, t); acc["n"] += len(g)
                acc["we"] += _word_edit(g.split(), t.split()); acc["wn"] += len(g.split())
        d["pred"]["lines"] = preds
    out = {"cer_all_pages": allp["e"] / max(allp["n"], 1), "wer_all_pages": allp["we"] / max(allp["wn"], 1),
           "cer_page0_as_theirs": first["e"] / max(first["n"], 1), "wer_page0_as_theirs": first["we"] / max(first["wn"], 1),
           "pages": len(data)}
    try:
        import torch
        from torchmetrics.detection.mean_ap import MeanAveragePrecision
        P, T = [], []
        for d in data:
            gt = ast.literal_eval(d["gt"]) if isinstance(d["gt"], str) else d["gt"]
            boxes = [l["bbox"] for l in d["pred"]["lines"]]
            P.append({"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), "scores": torch.tensor([l["conf"] for l in d["pred"]["lines"]], dtype=torch.float32),
                      "labels": torch.zeros(len(boxes), dtype=torch.int64)})
            gb = [[b["bbox"]["x1"], b["bbox"]["y1"], b["bbox"]["x2"], b["bbox"]["y2"]] for b in gt]
            T.append({"boxes": torch.tensor(gb, dtype=torch.float32).reshape(-1, 4), "labels": torch.zeros(len(gb), dtype=torch.int64)})
        mp = MeanAveragePrecision(box_format="xyxy"); mp.update(P, T); r = mp.compute()
        out["map50"] = float(r["map_50"]); out["map50_95"] = float(r["map"])
        out["note_map"] = "boxes after their post_process merge, as their metric.py does"
    except ImportError:
        out["map"] = "not computed: needs torch + torchmetrics + pycocotools"
    return out


# ------------------------------------------------------------------ layout (BCE-Arabic, 11 classes)

def bce_gt(item: dict):
    """Their ground truth for a BCE page (layout-eval/rt_detr_bcelayout.py), normalised boxes and class ids."""
    src = (REPO / "layout-eval/rt_detr_bcelayout.py").read_text(encoding="utf-8")
    ns: dict = {}
    for name in ("BCE_LABELS", "UNIFIED_LABELS"):
        m = re.search(rf"^{name} = \{{.*?^\}}", src, re.S | re.M)
        exec(m.group(0), ns)
    region_types = ast.literal_eval(item["region_types"])
    text_types = ast.literal_eval(item["text_types"])
    try:
        bboxes = ast.literal_eval(item["normalized_bounding_boxes"])
    except Exception:
        bboxes = []
    boxes, labels, seen = [], [], set()
    for i, (bbox, r_type) in enumerate(zip(bboxes, region_types)):
        if len(bbox) >= 4 and tuple(bbox[:4]) not in seen:
            seen.add(tuple(bbox[:4]))
            t_type = text_types[i] if i < len(text_types) else None
            lab = "Table" if r_type == "TableRegion" else ns["BCE_LABELS"].get(f"{t_type}__{r_type}" if t_type else r_type, ns["BCE_LABELS"][r_type])
            boxes.append(list(bbox[:4])); labels.append(ns["UNIFIED_LABELS"].get(lab, 0))
    return boxes, labels


def score_layout(res: Path, model: str):
    import torch
    mu = _load("layout-eval", "metrics_utils")
    data = json.loads((res / f"{model}.json").read_text(encoding="utf-8"))
    P, T, prf = [], [], []
    for d in data:
        gb, gl = bce_gt(d["gt"])
        pb = [r["bbox"] for r in d["pred"]]
        p = {"boxes": torch.tensor(pb, dtype=torch.float32).reshape(-1, 4), "scores": torch.ones(len(pb)),
             "labels": torch.tensor([r["label_id"] for r in d["pred"]], dtype=torch.int64)}
        t = {"boxes": torch.tensor(gb, dtype=torch.float32).reshape(-1, 4), "labels": torch.tensor(gl, dtype=torch.int64)}
        P.append(p); T.append(t)
        _, macro = mu.calculate_detailed_metrics(p, t)
        prf.append(macro)
    out = {"pages": len(data), "pages_with_no_prediction": sum(1 for d in data if not d["pred"]),
           "precision": avg([m["precision"] for m in prf]), "recall": avg([m["recall"] for m in prf]), "f1": avg([m["f1"] for m in prf]),
           "note": "theirs skip pages where the model predicts nothing; these are kept here (scored as misses)"}
    try:
        from torchmetrics.detection.mean_ap import MeanAveragePrecision
        mp = MeanAveragePrecision(box_format="xyxy"); mp.update(P, T); r = mp.compute()
        out["map50"] = float(r["map_50"]); out["map50_95"] = float(r["map"])
        keep = [i for i, d in enumerate(data) if d["pred"]]  # as theirs: pages with no prediction dropped
        if len(keep) < len(data):
            mp = MeanAveragePrecision(box_format="xyxy"); mp.update([P[i] for i in keep], [T[i] for i in keep]); r = mp.compute()
            out["official_skip_empty"] = {"pages": len(keep), "map50": float(r["map_50"]), "map50_95": float(r["map"]),
                                          "precision": avg([prf[i]["precision"] for i in keep]), "recall": avg([prf[i]["recall"] for i in keep]),
                                          "f1": avg([prf[i]["f1"] for i in keep])}
    except ImportError:
        out["map"] = "not computed: needs torchmetrics + pycocotools"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["tables", "lines", "bcelayout", "ocr", "pdfs", "misraj_kitab", "misraj_dococr"])
    ap.add_argument("--model", default="ocrl_gpu")
    ap.add_argument("--runs", default=str(RUNS))
    ap.add_argument("--results", default="", help="a results directory to score in place of <runs>/<task>/results")
    ap.add_argument("--jobs", type=int, default=1, help="TEDS processes (1 on the laptop)")
    a = ap.parse_args()
    res = Path(a.results) if a.results else Path(a.runs) / a.task / "results"
    if a.task == "tables":
        r = score_tables(res, a.model, a.jobs)
    elif a.task in ("pdfs", "misraj_kitab", "misraj_dococr"):
        r = score_markdown(res, a.model, a.jobs)
    elif a.task == "ocr":
        r = score_ocr(res, a.model)
    elif a.task == "lines":
        r = score_lines(res, a.model)
    else:
        r = score_layout(res, a.model)
    print(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
