"""Per-sample scores for the worst-case look (evaluation only; run where score.py runs).

    python -I scripts/kitab/worst.py --task pdfs|misraj_kitab|misraj_dococr|tables [--k 8]

Markdown tasks: per-sample chrF (sacrebleu sentence_chrf on the benchmark's normalised text), length ratio
pred/gt, number of gt/pred tables and best TEDS per gt table. Tables: per-sample TEDS (HTML) or exact-cell
Jaccard (CSV), with gt/pred row and column counts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import score  # noqa: E402


def md(task, k, jobs):
    pm = score._load("pdfs-eval", "metrics")
    from sacrebleu import sentence_chrf
    data = json.loads((score.RUNS / task / "results/ocrl_gpu.json").read_text(encoding="utf-8"))
    recs = {}
    for f in sorted((score.RUNS / task).glob("ocrl_gpu.records*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line); recs[r["idx"]] = r
    teds = pm.TEDS(n_jobs=jobs)
    rows = []
    for s in data:
        p, g = pm.preprocess_arabic_text(s["pred"]["text"]), pm.preprocess_arabic_text(s["gt"]["text"])
        c = sentence_chrf(p, [g]).score
        tb = []
        for gt in s["gt"]["tables"]:
            best = 0.0
            for pt in s["pred"]["tables"]:
                best = max(best, teds.evaluate(pm.aug_html(pm.preprocess_arabic_text(pt)), pm.aug_html(pm.preprocess_arabic_text(gt))))
            tb.append(round(best, 2))
        r = recs.get(s["idx"], {})
        rows.append({"idx": s["idx"], "key": r.get("key"), "chrf": round(c, 1), "len_ratio": round(len(p) / max(len(g), 1), 2),
                     "gt_tables": len(s["gt"]["tables"]), "pred_tables": len(s["pred"]["tables"]), "teds": tb,
                     "error": r.get("error", "")[:80], "scale": r.get("scale")})
    rows.sort(key=lambda x: x["chrf"])
    for x in rows[:k]:
        print(json.dumps(x, ensure_ascii=False))
    tabs = [x for x in rows if x["gt_tables"]]
    print(f"docs {len(rows)}; with gt tables {len(tabs)}; of those with no predicted table {sum(1 for x in tabs if not x['pred_tables'])}; "
          f"docs with predicted tables but none in gt {sum(1 for x in rows if x['pred_tables'] and not x['gt_tables'])}")
    print("mean sentence chrF", round(sum(x["chrf"] for x in rows) / len(rows), 1),
          "| len_ratio<0.5:", sum(1 for x in rows if x["len_ratio"] < 0.5), "| >1.5:", sum(1 for x in rows if x["len_ratio"] > 1.5))
    Path(score.RUNS / task / "per_sample.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def tables(k, jobs):
    tm = score._load("tables-eval", "teds_metric")
    dm = score._load("tables-eval", "df_metric")
    res = score.RUNS / "tables/results"
    html = json.loads((res / "ocrl_gpu_html.json").read_text(encoding="utf-8"))
    teds = tm.TEDS(n_jobs=jobs)
    rows = []
    for d in html:
        s = teds.evaluate(tm.aug_html(d["pred"]), tm.aug_html(d["gt"])) if d["pred"] else 0.0
        rows.append({"kind": "html", "idx": d["idx"], "type": d["type"], "score": round(s, 3),
                     "gt_rows": d["gt"].count("<tr"), "pred_rows": d["pred"].count("<tr"),
                     "gt_cells": d["gt"].count("<td") + d["gt"].count("<th"), "pred_cells": d["pred"].count("<td") + d["pred"].count("<th")})
    csv_ = json.loads((res / "ocrl_gpu_csv.json").read_text(encoding="utf-8"))
    for d in csv_:
        try:
            s = dm.compare_dataframes(dm.safe_to_df(d["gt"]), dm.safe_to_df(d["pred"]))
        except Exception:
            s = 0.0
        g, p = d["gt"].strip().splitlines(), (d["pred"] or "").strip().splitlines()
        rows.append({"kind": "csv", "idx": d["idx"], "type": d["type"], "score": round(s, 3), "gt_rows": len(g), "pred_rows": len(p),
                     "gt_head": g[0][:80] if g else "", "pred_head": p[0][:80] if p else ""})
    for kind in ("html", "csv"):
        rs = sorted((r for r in rows if r["kind"] == kind), key=lambda r: r["score"])
        print(f"--- {kind}: {len(rs)}; empty pred {sum(1 for r in rs if r['pred_rows'] == 0)}; "
              f"row count equal {sum(1 for r in rs if r['pred_rows'] == r['gt_rows'])}")
        for r in rs[:k]:
            print(json.dumps(r, ensure_ascii=False))
    Path(score.RUNS / "tables/per_sample.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    tables(a.k, a.jobs) if a.task == "tables" else md(a.task, a.k, a.jobs)
