"""Scorer cross-check for Misraj-DocOCR (laptop, no GPU): Nuqta's PUBLISHED predictions through OUR scorer, and OUR
predictions through NUQTA's scorer (their benchmarks/score.py, the Baseer §7.1 recipe), so a gap can be split into
"model" and "scorer".

    /home/yassine/data/kitab/venv/bin/python -I scripts/nuqta/xscore.py --nuqta-repo <clone of nuqta-ocr> [--jobs 2]

Writes out/nuqta/xscore/: results/<name>.json in our format (scored by scripts/kitab/score.py) and <name>.jsonl in
theirs ({"id","ref","hyp"}). Sample ids: theirs are "<parquet stem>:<row over the whole set>", which is our idx.
"""
from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/kitab"))
import convert  # noqa: E402

OUT = ROOT / "out/nuqta/xscore"


def our_records(task: str) -> dict[int, dict]:
    recs = {}
    for f in glob.glob(str(ROOT / f"out/kitab/runs/{task}/ocrl_gpu.records*.jsonl")):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            recs[r["idx"]] = r
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nuqta-repo", required=True)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    repo = Path(a.nuqta_repo)
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    recs = our_records("misraj_dococr")
    ids = {}
    # 1) their predictions -> our format
    for f in sorted((repo / "benchmarks/predictions/misraj_dococr").glob("nuqta-ocr-*.jsonl")):
        name = f.stem.replace("nuqta-ocr-", "pub_").replace("-", "_").replace(".", "p")
        lst = []
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            i = int(r["id"].split(":")[1])
            ids[i] = r["id"]
            assert recs[i]["gt_markdown"] == r["ref"]
            text, tables = convert.split_markdown(r["hyp"] or "")
            lst.append({"idx": i, "gt": recs[i]["gt"], "pred": {"text": text, "tables": tables}})
        lst.sort(key=lambda d: d["idx"])
        (OUT / "results" / f"{name}.json").write_text(json.dumps(lst, ensure_ascii=False), encoding="utf-8")
        print(name, len(lst), flush=True)
    # 2) our predictions -> their format
    with open(OUT / "misraj_dococr_ours.jsonl", "w", encoding="utf-8") as fh:
        for i in sorted(recs):
            fh.write(json.dumps({"id": ids.get(i, str(i)), "ref": recs[i]["gt_markdown"],
                                 "hyp": recs[i]["pred"].get("markdown", "")}, ensure_ascii=False) + "\n")
    py = sys.executable
    for name in sorted(p.stem for p in (OUT / "results").glob("pub_*.json")):
        print(f"== OUR scorer on their published {name}", flush=True)
        subprocess.run([py, "-I", str(ROOT / "scripts/kitab/score.py"), "--task", "misraj_dococr", "--model", name,
                        "--results", str(OUT / "results"), "--jobs", str(a.jobs)], check=False)
    # their scorer is third-party code: it runs on the rented machine only (scripts/nuqta/box_*.sh), never here
    print(f"their-format file of our predictions: {OUT / 'misraj_dococr_ours.jsonl'}", flush=True)


if __name__ == "__main__":
    main()
