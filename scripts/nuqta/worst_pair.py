"""Per-sample scores of two result files of the same Markdown task, side by side (for the worst-case look).

    /home/yassine/data/kitab/venv/bin/python -I scripts/nuqta/worst_pair.py --task misraj_dococr \
        --a out/kitab/runs/misraj_dococr/results/ocrl_gpu.json --b out/nuqta/runs/misraj_dococr/results/nuqta_4b_raw.json
Prints, for each file, its k worst samples by chrF and the samples where each beats the other most; writes the full
table to out/nuqta/worst_<task>_<b name>.json. Per sample: chrF (sacrebleu sentence_chrf on the benchmark's
normalised text), length ratio pred/gt, best TEDS per gt table.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/kitab"))
import score  # noqa: E402


def per_sample(path: Path, pm, teds):
    from sacrebleu import sentence_chrf
    out = {}
    for s in json.loads(path.read_text(encoding="utf-8")):
        p, g = pm.preprocess_arabic_text(s["pred"]["text"]), pm.preprocess_arabic_text(s["gt"]["text"])
        tb = []
        for gt in s["gt"]["tables"]:
            tb.append(round(max([teds.evaluate(pm.aug_html(pm.preprocess_arabic_text(pt)), pm.aug_html(pm.preprocess_arabic_text(gt)))
                                 for pt in s["pred"]["tables"]] or [0.0]), 2))
        out[s["idx"]] = {"chrf": round(sentence_chrf(p, [g]).score, 1), "len_ratio": round(len(p) / max(len(g), 1), 2),
                         "gt_tables": len(s["gt"]["tables"]), "pred_tables": len(s["pred"]["tables"]), "teds": tb}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--k", type=int, default=8)
    x = ap.parse_args()
    pm = score._load("pdfs-eval", "metrics")
    teds = pm.TEDS(n_jobs=1)
    A, B = per_sample(Path(x.a), pm, teds), per_sample(Path(x.b), pm, teds)
    rows = [{"idx": i, "a": A[i], "b": B.get(i)} for i in sorted(A)]
    Path(ROOT / "out/nuqta").mkdir(exist_ok=True)
    (ROOT / f"out/nuqta/worst_{x.task}_{Path(x.b).stem}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    for lab in ("a", "b"):
        print(f"--- worst {x.k} of {lab} ({x.a if lab == 'a' else x.b}) by chrF")
        for r in sorted(rows, key=lambda r: r[lab]["chrf"])[: x.k]:
            print(r["idx"], "a", r["a"], "| b", r["b"])
    tb = [r for r in rows if r["a"]["teds"]]
    print(f"--- table pages: {len(tb)}; worst {x.k} of b by mean TEDS")
    for r in sorted(tb, key=lambda r: sum(r["b"]["teds"]) / len(r["b"]["teds"]))[: x.k]:
        print(r["idx"], "a", r["a"]["teds"], r["a"]["pred_tables"], "| b", r["b"]["teds"], r["b"]["pred_tables"])
    d = sorted(rows, key=lambda r: r["b"]["chrf"] - r["a"]["chrf"])
    print("--- a beats b most (chrF):", [(r["idx"], r["a"]["chrf"], r["b"]["chrf"]) for r in d[: x.k]])
    print("--- b beats a most (chrF):", [(r["idx"], r["a"]["chrf"], r["b"]["chrf"]) for r in d[-x.k:]])


if __name__ == "__main__":
    main()
